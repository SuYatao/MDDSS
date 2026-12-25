"""Supervised training entry for multi-tissue fetal-brain segmentation."""
import argparse
import hashlib
import os
import time
from typing import Dict, Optional, Tuple

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

from datasets import build_dataset, get_data_split_indices
from experiments import ExperimentArtifacts, load_resolved_config
from experiments.evaluators import evaluate_feta
from models.fetal_brain_seg import build_fetal_brain_segmentation_model as build_segmentation_model
from models.fetal_brain_seg import MultiTissueSegmentationLoss
from models.innovation1 import TrustedDeformationManifoldAugmenter
from utils.matplotlib_style import configure_matplotlib_fonts
from utils import (
    compute_multitissue_dice,
    get_device,
    load_checkpoint,
    print_model_summary,
    save_checkpoint,
    set_seed,
    ABLATIONS,
    EXPERIMENTS,
    apply_experiment_preset,
    configure_runtime_parallelism,
    data_loader_kwargs,
)


def load_config(path: str) -> Dict:
    return load_resolved_config(path)


def _build_artifacts(config: Dict) -> ExperimentArtifacts:
    output_cfg = config.setdefault("output", {})
    run_dir = str(output_cfg.get("run_dir", "")).strip()
    if not run_dir:
        output_root = output_cfg.get("output_dir", "./outputs")
        experiment_name = output_cfg.get("segmentation_experiment_name", "multi_tissue_seg")
        run_dir = os.path.abspath(os.path.join(output_root, experiment_name))
        output_cfg["run_dir"] = run_dir
    return ExperimentArtifacts(run_dir, resolved_config=config)


def _checkpoint_paths(artifacts: ExperimentArtifacts):
    return {
        "last": str(artifacts.checkpoints_dir / "last.pth"),
        "best": str(artifacts.checkpoints_dir / "best.pth"),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_segmentation_curves(history, figures_dir) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_fonts()

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(title="Segmentation loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, [row["train_mean_dice"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_mean_dice"] for row in history], label="validation")
    axes[1].set(title="Mean Dice", xlabel="Epoch", ylabel="Dice", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    output = os.path.join(str(figures_dir), "segmentation_training_curves.png")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _build_loaders(config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["segmentation_training"]
    common = dict(
        data_path=data_cfg["data_path"],
        atlas_path=data_cfg.get("atlas_path") or None,
        atlas_dir=data_cfg.get("atlas_dir") or None,
        atlas_min_age=data_cfg.get("atlas_min_age", 21),
        atlas_max_age=data_cfg.get("atlas_max_age", 38),
        atlas_interpolation=data_cfg.get("atlas_interpolation", True),
        crl_tissue_prior=data_cfg.get("crl_tissue_prior", True),
        mask_path=data_cfg.get("mask_path") or None,
        gestational_age_path=data_cfg.get("gestational_age_path") or None,
        default_gestational_age=data_cfg.get(
            "default_gestational_age",
            config.get("loss", {}).get("gestational_age_conditioning", {}).get("default_age", 28.0),
        ),
        prob_atlas_path=data_cfg.get("prob_atlas_path") or None,
        tissue_atlas_paths=data_cfg.get("tissue_atlas_paths") or None,
        input_size=model_cfg.get("input_size", 64),
        input_preprocessed=data_cfg.get("input_preprocessed", False),
        atlas_preprocessed=data_cfg.get("atlas_preprocessed", False),
        augmentation_cfg=config.get("data_augmentation", {}),
    )
    if common["mask_path"] is None:
        raise ValueError("data.mask_path is required for supervised multi-tissue segmentation")

    training_dataset = build_dataset(augment=True, **common)
    validation_dataset = build_dataset(augment=False, **common)
    if training_dataset.file_list != validation_dataset.file_list:
        raise RuntimeError("Training and evaluation datasets do not contain the same ordered files")
    split_indices = get_data_split_indices(
        training_dataset.file_list,
        data_cfg.get("split", {}),
    )

    loader_args = data_loader_kwargs(
        config,
        batch_size=int(train_cfg.get("batch_size", 1)),
    )
    train_loader = DataLoader(
        Subset(training_dataset, split_indices["train"]), shuffle=True, **loader_args
    )
    val_loader = DataLoader(
        Subset(validation_dataset, split_indices["val"]), shuffle=False, **loader_args
    )
    test_loader = DataLoader(
        Subset(validation_dataset, split_indices["test"]), shuffle=False, **loader_args
    )
    return train_loader, val_loader, test_loader


def _run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    amp=False,
    trusted_augmenter: Optional[TrustedDeformationManifoldAugmenter] = None,
    frozen_mdm=None,
):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "ce_loss": 0.0, "dice_loss": 0.0, "aux_loss": 0.0}
    metrics_total = 0.0
    samples = 0
    augmentation_attempted = 0.0
    augmentation_accepted = 0.0
    augmentation_diagnostics = {}

    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        tissue_prior = batch.get("tissue_prior")
        if tissue_prior is not None:
            tissue_prior = tissue_prior.to(device, non_blocking=True)
        if training and trusted_augmenter is not None:
            if frozen_mdm is None:
                raise RuntimeError("Trusted deformation augmentation requires a frozen MDM model")
            if "template" not in batch or "gestational_age" not in batch:
                raise RuntimeError(
                    "Trusted deformation augmentation requires template and gestational_age in each batch"
                )
            template = batch["template"].to(device, non_blocking=True)
            gestational_age = batch["gestational_age"].to(device, non_blocking=True)
            image, target, tissue_prior, augmentation_stats = trusted_augmenter(
                frozen_mdm,
                image,
                target,
                template,
                gestational_age,
                tissue_prior=tissue_prior,
            )
            augmentation_attempted += augmentation_stats.get("attempted_count", 0.0)
            augmentation_accepted += augmentation_stats.get("accepted_count", 0.0)
            attempted = augmentation_stats.get("attempted_count", 0.0)
            for key, value in augmentation_stats.items():
                if key in {"attempted_count", "accepted_count", "attempt_rate", "accept_rate"}:
                    continue
                augmentation_diagnostics[key] = augmentation_diagnostics.get(key, 0.0) + value * attempted
        if target.ndim == 5 and target.size(1) == 1:
            target_for_check = target[:, 0]
        else:
            target_for_check = target
        if target_for_check.max().item() >= model.num_tissues:
            raise ValueError(
                f"Label value {target_for_check.max().item()} exceeds num_tissues={model.num_tissues}"
            )

        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            with autocast(enabled=amp and torch.cuda.is_available()):
                output = model(image, tissue_prior=tissue_prior)
                losses = criterion(output, target)
            if training:
                if scaler is not None:
                    scaler.scale(losses["loss"]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()

        batch_size = image.size(0)
        samples += batch_size
        for key in totals:
            totals[key] += float(losses[key].detach()) * batch_size
        dice = compute_multitissue_dice(output["logits"], target, model.num_tissues)
        metrics_total += dice["mean_dice"] * batch_size

    denominator = max(samples, 1)
    result = {key: value / denominator for key, value in totals.items()}
    result["mean_dice"] = metrics_total / denominator
    if trusted_augmenter is not None:
        result["augmentation_attempt_rate"] = augmentation_attempted / denominator
        result["augmentation_accept_rate"] = augmentation_accepted / max(augmentation_attempted, 1.0)
        for key, value in augmentation_diagnostics.items():
            result[f"augmentation_{key}"] = value / max(augmentation_attempted, 1.0)
    return result


def _build_frozen_mdm_for_augmentation(
    config: Dict,
    checkpoint_path: str,
    device: torch.device,
    artifacts: ExperimentArtifacts,
):
    """Rebuild and freeze the exact MDM stored in the pretraining checkpoint."""
    augmentation_cfg = config.get("innovation1", {}).get(
        "trusted_deformation_augmentation", {}
    )
    if not augmentation_cfg.get("enabled", False):
        return None, None
    if not checkpoint_path:
        raise RuntimeError(
            "Small innovation 1-4 is enabled, but segmentation.pretrained_mdm is empty. "
            "Provide the complete innovation-1 MDM checkpoint."
        )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Trusted augmentation MDM checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source_config = checkpoint.get("config")
    if not isinstance(source_config, dict):
        raise RuntimeError(
            "The MDM checkpoint does not contain its source config; it cannot be safely "
            "reconstructed for trusted deformation augmentation."
        )
    method = str(source_config.get("pretraining", {}).get("method", "mdm")).lower()
    if method != "mdm":
        raise RuntimeError(
            f"Trusted deformation augmentation requires an MDM checkpoint, got method={method}"
        )
    from pretrain_mdm import build_model as build_mdm_model

    frozen_mdm = build_mdm_model(source_config, device)
    state = dict(checkpoint.get("model", checkpoint))
    source_keys = {key for key in state if key != "_mdm_config"}
    current_state = frozen_mdm.state_dict()
    compatible_keys = {
        key for key in source_keys
        if key in current_state and getattr(state[key], "shape", None) == current_state[key].shape
    }
    load_result = frozen_mdm.load_state_dict_with_config(dict(state), strict=False)
    if "proj_warp.weight" not in compatible_keys or "proj_warp.bias" not in compatible_keys:
        raise RuntimeError("The trusted augmenter could not load both MDM deformation-head parameters")
    frozen_mdm.eval()
    for parameter in frozen_mdm.parameters():
        parameter.requires_grad_(False)

    augmenter = TrustedDeformationManifoldAugmenter(augmentation_cfg).to(device)
    report = {
        "enabled": True,
        "checkpoint": os.path.abspath(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "source_method": method,
        "loaded_parameters": len(compatible_keys),
        "source_parameters": len(source_keys),
        "missing_parameters": list(load_result.missing_keys),
        "unexpected_parameters": list(load_result.unexpected_keys),
        "frozen": True,
        "configuration": augmentation_cfg,
    }
    artifacts.write_json("trusted_deformation_augmentation_setup.json", report)
    print(
        "[Innovation 1-4] trusted deformation augmentation enabled | "
        f"loaded={len(compatible_keys)}/{len(source_keys)} | checkpoint={checkpoint_path}"
    )
    return augmenter, frozen_mdm


def main():
    parser = argparse.ArgumentParser(description="Multi-tissue fetal-brain segmentation")
    parser.add_argument("--config", default="configs/fetal_brain_segmentation_config.json")
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENTS,
        default=None,
        help="Override experiment.active from JSON.",
    )
    parser.add_argument(
        "--ablate",
        nargs="*",
        choices=ABLATIONS,
        default=None,
        help="Override experiment.ablations from JSON.",
    )
    parser.add_argument(
        "--pretrained-mdm",
        default="",
        help="Optional MDM checkpoint. Use the pretraining checkpoint from the same fold.",
    )
    parser.add_argument(
        "--test-checkpoint",
        default="",
        help="Evaluate one trained segmentation checkpoint on the held-out test split and exit",
    )
    args = parser.parse_args()
    source_config = load_config(args.config)
    experiment_cfg = source_config.get("experiment", {})
    experiment = args.experiment or experiment_cfg.get("active", "innovation1")
    ablations = args.ablate if args.ablate is not None else experiment_cfg.get("ablations", [])
    config = apply_experiment_preset(
        source_config,
        experiment=experiment,
        ablations=ablations,
        stage="segmentation",
    )
    if args.pretrained_mdm:
        config.setdefault("segmentation", {})["pretrained_mdm"] = args.pretrained_mdm
    print(f"[Config] experiment={experiment} | ablations={ablations}")
    set_seed(int(config.get("misc", {}).get("seed", 42)))
    device = get_device(verbose=True)
    configure_runtime_parallelism(config)

    artifacts = _build_artifacts(config)
    checkpoint_paths = _checkpoint_paths(artifacts)
    model_name = config.get("segmentation", {}).get("model_name", "proposed")
    model = build_segmentation_model(config).to(device)
    print_model_summary(model, str(model_name))

    train_loader, val_loader, test_loader = _build_loaders(config)
    print(
        f"[Data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"test_reserved={len(test_loader.dataset)}"
    )

    seg_cfg = config.get("segmentation", {})
    train_cfg = config.get("segmentation_training", {})
    pretrained = seg_cfg.get("pretrained_mdm", "")
    if pretrained and not args.test_checkpoint:
        pretrained = os.path.abspath(pretrained)
        if not os.path.isfile(pretrained):
            raise FileNotFoundError(f"Pretrained MDM checkpoint not found: {pretrained}")
        report = model.load_mdm_pretrained(pretrained)
        report["checkpoint"] = pretrained
        report["checkpoint_sha256"] = _sha256(pretrained)
        report["transfer_mode"] = "weight_init"
        report["target_model"] = str(model_name)
        report["source_model"] = config.get("pretraining", {}).get("method", "mdm")
        report["architecture"] = getattr(model, "architecture_metadata", {})
        minimum_loaded = int(seg_cfg.get("pretrained_min_loaded", 1))
        if int(report.get("loaded", 0)) < minimum_loaded:
            raise RuntimeError(
                f"MDM transfer loaded {report.get('loaded', 0)} parameters, "
                f"but at least {minimum_loaded} are required."
            )
        if bool(seg_cfg.get("require_mdm_flow_head", False)) and int(
            report.get("mdm_flow_parameters_loaded", 0)
        ) < 2:
            raise RuntimeError(
                "The configured Scheme-A transfer requires both MDM deformation-head "
                "parameters, but they were not loaded."
            )
        artifacts.write_json("pretrained_transfer_report.json", report)
        print(
            "[Pretrained MDM] "
            f"loaded={report['loaded']} "
            f"encoder={report.get('encoder_parameters_loaded', 0)} "
            f"decoder={report.get('decoder_parameters_loaded', 0)} "
            f"flow={report.get('mdm_flow_parameters_loaded', 0)} "
            f"checkpoint={pretrained}"
        )

    if args.test_checkpoint:
        trusted_augmenter, frozen_mdm = None, None
    else:
        trusted_augmenter, frozen_mdm = _build_frozen_mdm_for_augmentation(
            config,
            pretrained,
            device,
            artifacts,
        )

    class_weights = seg_cfg.get("class_weights")
    class_weights_tensor = torch.tensor(class_weights, device=device) if class_weights else None
    criterion = MultiTissueSegmentationLoss(
        num_tissues=model.num_tissues,
        class_weights=class_weights_tensor,
        dice_weight=train_cfg.get("dice_weight", 1.0),
        ce_weight=train_cfg.get("ce_weight", 1.0),
        auxiliary_weight=train_cfg.get("auxiliary_weight", 0.3),
    ).to(device)

    if args.test_checkpoint:
        if not os.path.isfile(args.test_checkpoint):
            raise FileNotFoundError(f"Test checkpoint not found: {args.test_checkpoint}")
        load_checkpoint(args.test_checkpoint, model, strict=True)
        with torch.no_grad():
            test_stats = _run_epoch(model, test_loader, criterion, device, amp=False)
        evaluation_cfg = config.get("evaluation", {})
        feta_result = evaluate_feta(
            model,
            test_loader,
            device,
            tissue_names=seg_cfg.get("tissue_names", []),
            output_dir=str(artifacts.run_dir),
            boundary_tolerance_mm=float(evaluation_cfg.get("boundary_tolerance_mm", 1.0)),
            save_predictions=bool(evaluation_cfg.get("save_predictions", True)),
            max_visualizations=int(evaluation_cfg.get("max_visualizations", 5)),
        )
        report = {
            "checkpoint": os.path.abspath(args.test_checkpoint),
            "losses": test_stats,
            "feta_internal_test": feta_result["summary"],
        }
        artifacts.write_json("metrics.json", report)
        artifacts.write_per_case_csv(feta_result["rows"], "per_case_metrics.csv")
        print(
            "[Held-out test] "
            + " ".join(f"{key}={value:.4f}" for key, value in test_stats.items())
        )
        print(f"[Detailed report] {artifacts.run_dir / 'metrics.json'}")
        return

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    amp_enabled = bool(train_cfg.get("amp", False))
    scaler = GradScaler() if amp_enabled and torch.cuda.is_available() else None

    best_dice = -1.0
    best_epoch = -1
    history = []
    epochs = int(train_cfg.get("epochs", 100))
    for epoch in range(epochs):
        epoch_start = time.time()
        train_stats = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            amp=amp_enabled,
            trusted_augmenter=trusted_augmenter,
            frozen_mdm=frozen_mdm,
        )
        with torch.no_grad():
            val_stats = _run_epoch(model, val_loader, criterion, device, amp=amp_enabled)
        print(
            f"[Epoch {epoch:04d}/{epochs}] "
            f"train_loss={train_stats['loss']:.4f} train_dice={train_stats['mean_dice']:.4f} "
            f"val_loss={val_stats['loss']:.4f} val_dice={val_stats['mean_dice']:.4f}"
        )
        if trusted_augmenter is not None:
            print(
                "[Innovation 1-4] "
                f"attempt={train_stats['augmentation_attempt_rate']:.3f} "
                f"accepted={train_stats['augmentation_accept_rate']:.3f} "
                f"fold={train_stats.get('augmentation_fold_fraction', float('nan')):.5f}"
            )
        row = {
            "epoch": epoch,
            "epoch_time_sec": time.time() - epoch_start,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in train_stats.items()},
            **{f"val_{key}": value for key, value in val_stats.items()},
        }
        history.append(row)
        artifacts.append_history(row)
        save_checkpoint(
            checkpoint_paths["last"],
            epoch,
            model,
            optimizer,
            -val_stats["mean_dice"],
            config,
            scaler,
        )
        if val_stats["mean_dice"] > best_dice:
            best_dice = val_stats["mean_dice"]
            best_epoch = epoch
            save_checkpoint(
                checkpoint_paths["best"],
                epoch,
                model,
                optimizer,
                -best_dice,
                config,
                scaler,
            )
            artifacts.write_json(
                "metrics.json",
                {
                    "stage": "supervised_segmentation_training",
                    "model_name": model_name,
                    "best_validation_mean_dice": best_dice,
                    "best_epoch": best_epoch,
                    "best_checkpoint": checkpoint_paths["best"],
                    "history_rows": len(history),
                    "internal_test_status": "reserved_not_evaluated_during_training",
                    "external_test_status": "not_used_for_training_or_model_selection",
                },
            )

    print(
        f"[Training complete] best_val_dice={best_dice:.4f} epoch={best_epoch} "
        f"checkpoint={checkpoint_paths['best']}"
    )
    _save_segmentation_curves(history, artifacts.figures_dir)
    if trusted_augmenter is not None:
        artifacts.write_json(
            "trusted_deformation_augmentation_summary.json",
            {
                "enabled": True,
                "epochs": [
                    {
                        key: value
                        for key, value in row.items()
                        if key.startswith("train_augmentation_") or key == "epoch"
                    }
                    for row in history
                ],
            },
        )


if __name__ == "__main__":
    main()
