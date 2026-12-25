"""Self-supervised MDM pretraining entry point."""

import argparse
import datetime
import json
import math
import os
import time
from typing import Optional

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset

from datasets import build_dataset, get_data_split_indices
from decoder import UNetDecoder
from encoder import DenseEncoder
from mdm import MDM
from models import build_encoder
from models.baselines.pretraining import build_pretraining_baseline
from models.innovation1.mask_curriculum import get_curriculum_mask_ratio
from experiments import ExperimentArtifacts, load_resolved_config
from experiments.evaluators import pretraining_diagnostics
from utils.matplotlib_style import configure_matplotlib_fonts
from utils import (
    MetricTracker,
    TensorBoardLogger,
    TrainingHistory,
    ABLATIONS,
    EXPERIMENTS,
    apply_experiment_preset,
    configure_runtime_parallelism,
    data_loader_kwargs,
    compute_segmentation_metrics,
    ensure_experiment_dirs,
    get_segmentation_target,
    get_device,
    get_param_groups,
    load_checkpoint,
    print_gpu_memory,
    print_model_summary,
    save_checkpoint,
    save_training_curves,
    set_seed,
    update_lr_wd,
)


def load_config(path: str) -> dict:
    return load_resolved_config(path)


def build_model(config: dict, device: torch.device) -> torch.nn.Module:
    method = str(config.get("pretraining", {}).get("method", "mdm")).lower()
    if method != "mdm":
        model = build_pretraining_baseline(config).to(device)
        print_model_summary(model, f"Comparison pretrainer: {method}")
        return model
    model_cfg = config["model"]
    loss_cfg = config.get("loss", {})

    enc: DenseEncoder = build_encoder(config)
    from models.build import build_decoder

    dec = build_decoder(
        config,
        enc_channels=enc.enc_feat_map_chs,
    )

    model = MDM(
        encoder=enc,
        decoder=dec,
        mask_ratio=model_cfg.get("mask_ratio", 0.6),
        norm_pix_loss=model_cfg.get("norm_pix_loss", True),
        loss_recon_weight=loss_cfg.get("recon_weight", 0.5),
        loss_warp_weight=loss_cfg.get("warp_weight", 0.5),
        loss_smooth_weight=loss_cfg.get("smooth_weight", 0.25),
        input_size=model_cfg.get("input_size", 64),
        ga_conditioning_cfg=loss_cfg.get("gestational_age_conditioning", {}),
        atlas_reg_cfg=loss_cfg.get("atlas_adaptive_regularization", {}),
        tissue_reg_cfg=loss_cfg.get("multi_tissue_adaptive_regularization", {}),
        tissue_masking_cfg=config.get("training", {}).get("mask_curriculum", {}),
    ).to(device)

    print_model_summary(model, "MDM")
    return model


def build_optimizer(model: torch.nn.Module, config: dict):
    train_cfg = config["training"]
    opt_name = train_cfg.get("optimizer", "adamw").lower()
    lr = train_cfg.get("lr", 1e-4)
    wd = train_cfg.get("weight_decay", 0.05)
    ada_beta2 = train_cfg.get("ada_beta2", 0.95)

    param_groups = get_param_groups(model)
    for pg in param_groups:
        if pg.get("weight_decay_apply", False):
            pg["weight_decay"] = wd

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, ada_beta2))
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    print(f"[Optimizer] {opt_name.upper()} | lr={lr} | weight_decay={wd}")
    return optimizer


def unpack_mdm_output(model_output):
    loss, recon_loss, smooth_loss, warp_loss = model_output[:4]
    recon_scale = model_output[4] if len(model_output) > 4 else loss.new_tensor(1.0)
    deform_scale = model_output[5] if len(model_output) > 5 else loss.new_tensor(1.0)
    mask_ratio = model_output[6] if len(model_output) > 6 else loss.new_tensor(float("nan"))
    return loss, recon_loss, smooth_loss, warp_loss, recon_scale, deform_scale, mask_ratio


def train_one_epoch(
    epoch: int,
    model: MDM,
    loader: DataLoader,
    optimizer,
    scaler: GradScaler,
    device: torch.device,
    config: dict,
    tb_logger: TensorBoardLogger,
    global_step: int,
) -> dict:
    model.train()
    tracker = MetricTracker()

    train_cfg = config["training"]
    total_epochs = train_cfg["epochs"]
    warmup_epochs = train_cfg.get("warmup_epochs", 10)
    lr = train_cfg["lr"]
    min_lr = train_cfg.get("min_lr", 1e-6)
    wd = train_cfg.get("weight_decay", 0.05)
    clip_grad = train_cfg.get("clip_grad", 3.0)
    amp_enabled = train_cfg.get("amp", True)
    print_freq = config["output"].get("print_freq", 50)

    total_iters = len(loader)
    warmup_iters = warmup_epochs * total_iters
    total_train_iters = total_epochs * total_iters

    for batch_idx, batch in enumerate(loader):
        cur_step = epoch * total_iters + batch_idx
        _, cur_lr, _, _ = update_lr_wd(
            optimizer,
            base_lr=lr,
            min_lr=min_lr,
            base_wd=wd,
            min_wd=1e-6,
            current_step=cur_step,
            warmup_steps=warmup_iters,
            total_steps=total_train_iters,
        )

        inp = batch["image"].to(device, non_blocking=True)
        ref = batch["template"].to(device, non_blocking=True)
        gestational_age = batch.get("gestational_age")
        if gestational_age is not None:
            gestational_age = gestational_age.to(device, non_blocking=True)
        prob_atlas = batch.get("prob_atlas")
        if prob_atlas is not None:
            prob_atlas = prob_atlas.to(device, non_blocking=True)
        tissue_prior = batch.get("tissue_prior")
        if tissue_prior is not None:
            tissue_prior = tissue_prior.to(device, non_blocking=True)
        cur_mask_ratio = get_curriculum_mask_ratio(config, cur_step, total_train_iters)

        if hasattr(model, "set_training_progress"):
            model.set_training_progress(
                epoch,
                batch_idx,
                total_iters,
                total_epochs,
            )

        with autocast(enabled=amp_enabled):
            model_output = model(
                inp,
                ref,
                amp=amp_enabled,
                gestational_age=gestational_age,
                atlas_prob=prob_atlas,
                tissue_prior=tissue_prior,
                mask_ratio=cur_mask_ratio,
            )
            (
                loss,
                recon_loss,
                smooth_loss,
                warp_loss,
                recon_scale,
                deform_scale,
                logged_mask_ratio,
            ) = unpack_mdm_output(model_output)

        if not math.isfinite(loss.item()):
            print(f"[Warn] epoch={epoch} batch={batch_idx} loss={loss.item():.4f}, skipped")
            optimizer.zero_grad()
            continue

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        tracker.update(
            loss=loss.item(),
            recon_loss=recon_loss.item(),
            smooth_loss=smooth_loss.item(),
            warp_loss=warp_loss.item(),
            lr=cur_lr,
            mask_ratio=logged_mask_ratio.item(),
            recon_scale=recon_scale.item(),
            deform_scale=deform_scale.item(),
        )

        tb_logger.set_step(global_step + batch_idx)
        tb_logger.update(
            head="train",
            loss=loss.item(),
            recon_loss=recon_loss.item(),
            smooth_loss=smooth_loss.item(),
            warp_loss=warp_loss.item(),
            lr=cur_lr,
            mask_ratio=logged_mask_ratio.item(),
            recon_scale=recon_scale.item(),
            deform_scale=deform_scale.item(),
        )

        if batch_idx % print_freq == 0 or batch_idx == total_iters - 1:
            print(
                f"[ep {epoch:04d}/{total_epochs} iter {batch_idx:04d}/{total_iters}] "
                f"loss={loss.item():.4f} "
                f"recon={recon_loss.item():.4f} "
                f"warp={warp_loss.item():.4f} "
                f"smooth={smooth_loss.item():.4f} "
                f"mask={logged_mask_ratio.item():.2f} "
                f"w_rec={recon_scale.item():.2f} "
                f"w_def={deform_scale.item():.2f} "
                f"lr={cur_lr:.2e}"
            )

    return {k: v.global_avg for k, v in tracker.meters.items()}


@torch.no_grad()
def evaluate_pretraining(model, loader, device, config) -> dict:
    """Evaluate pretext metrics on the reserved validation partition only."""
    model.eval()
    tracker = MetricTracker()
    target_ratio = float(
        config.get("training", {}).get("mask_curriculum", {}).get(
            "end_ratio", config.get("model", {}).get("mask_ratio", 0.6)
        )
    )
    for batch in loader:
        inp = batch["image"].to(device, non_blocking=True)
        ref = batch["template"].to(device, non_blocking=True)
        ga = batch.get("gestational_age")
        prior = batch.get("tissue_prior")
        atlas_prob = batch.get("prob_atlas")
        if ga is not None:
            ga = ga.to(device, non_blocking=True)
        if prior is not None:
            prior = prior.to(device, non_blocking=True)
        if atlas_prob is not None:
            atlas_prob = atlas_prob.to(device, non_blocking=True)
        output = model(
            inp,
            ref,
            amp=False,
            gestational_age=ga,
            atlas_prob=atlas_prob,
            tissue_prior=prior,
            mask_ratio=target_ratio,
        )
        loss, recon, smooth, warp, _, _, ratio = unpack_mdm_output(output)
        metrics = {
            "loss": float(loss),
            "recon_loss": float(recon),
            "smooth_loss": float(smooth),
            "warp_loss": float(warp),
            "mask_ratio": float(ratio),
        }
        metrics.update(
            {key: value for key, value in pretraining_diagnostics(model).items() if value is not None}
        )
        tracker.update(**metrics)
    return {key: meter.global_avg for key, meter in tracker.meters.items()}


def export_pretraining_snapshot(model, path: str) -> Optional[str]:
    values = getattr(model, "last_diagnostics", None)
    if not values:
        return None
    arrays = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            # Most diagnostics have a leading batch dimension, but auxiliary
            # objectives (for example TransVW's classification loss) are scalar
            # tensors.  Indexing a scalar with ``[:1]`` raises IndexError after
            # training has already completed, preventing the downstream stage
            # from starting.  Store scalars as one-element arrays and retain the
            # first sample for batched diagnostics.
            tensor = value.detach().cpu()
            tensor = tensor.reshape(1) if tensor.ndim == 0 else tensor[:1]
            arrays[key] = tensor.numpy().astype(np.float16)
    if not arrays:
        return None
    np.savez_compressed(path, **arrays)
    return path


def save_pretraining_diagnostic_figure(model, path: str) -> Optional[str]:
    values = getattr(model, "last_diagnostics", None)
    if not values or not torch.is_tensor(values.get("reconstruction")):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_fonts()

    def array(name):
        value = values.get(name)
        return None if not torch.is_tensor(value) else value[0].detach().cpu().float().numpy()

    image = array("input")[0]
    masked = array("masked_input")[0]
    reconstruction = array("reconstruction")[0]
    template_value = array("template")
    warped_value = array("warped")
    template = template_value[0] if template_value is not None else np.zeros_like(image)
    warped = warped_value[0] if warped_value is not None else np.zeros_like(image)
    flow = array("flow")
    foreground_area = (image != 0).sum(axis=(1, 2))
    z = int(foreground_area.argmax()) if foreground_area.any() else image.shape[0] // 2
    if flow is not None:
        magnitude = np.linalg.norm(flow, axis=0)
        grad_z = np.gradient(flow, axis=1)
        grad_y = np.gradient(flow, axis=2)
        grad_x = np.gradient(flow, axis=3)
        jacobian = (
            (1 + grad_z[0]) * ((1 + grad_y[1]) * (1 + grad_x[2]) - grad_x[1] * grad_y[2])
            - grad_y[0] * (grad_z[1] * (1 + grad_x[2]) - grad_x[1] * grad_z[2])
            + grad_x[0] * (grad_z[1] * grad_y[2] - (1 + grad_y[1]) * grad_z[2])
        )
    else:
        magnitude = np.zeros_like(image)
        jacobian = np.ones_like(image)
    panels = [image, masked, reconstruction, template, warped, magnitude, jacobian]
    titles = ["T2", "Masked input", "Reconstruction", "GA atlas", "Warped T2", "Flow magnitude", "Jacobian"]
    figure, axes = plt.subplots(1, 7, figsize=(21, 4))
    for axis, panel, title in zip(axes, panels, titles):
        cmap = "turbo" if title == "Flow magnitude" else ("coolwarm" if title == "Jacobian" else "gray")
        axis.imshow(panel[z], cmap=cmap)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"Pretraining diagnostics | slice={z}")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def export_branch_weight_grid(model, figures_dir: str) -> Optional[dict]:
    modulator = getattr(model, "branch_modulator", None)
    if modulator is None:
        return None
    ages = torch.linspace(modulator.min_age, modulator.max_age, 41, device=next(model.parameters()).device)
    with torch.no_grad():
        recon, deform = modulator(ages, batch=ages.numel(), device=ages.device)
    values = {
        "gestational_age_weeks": ages.cpu().tolist(),
        "reconstruction_branch_weight": recon[:, 0].cpu().tolist(),
        "deformation_branch_weight": deform[:, 0].cpu().tolist(),
    }
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_fonts()

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(values["gestational_age_weeks"], values["reconstruction_branch_weight"], label="reconstruction")
    axis.plot(values["gestational_age_weeks"], values["deformation_branch_weight"], label="deformation")
    axis.set(xlabel="Gestational age (weeks)", ylabel="Adaptive branch weight", title="Gestational-age adaptive branch weights")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(figures_dir, "gestational_branch_weights.png"), dpi=180)
    plt.close(figure)
    return values


def _extract_segmentation_output(model_output) -> Optional[torch.Tensor]:
    """Return a spatial prediction tensor from common segmentation model outputs."""
    if torch.is_tensor(model_output):
        return model_output if model_output.ndim >= 4 else None

    if isinstance(model_output, dict):
        for key in ("segmentation", "seg_logits", "logits", "pred", "output"):
            value = model_output.get(key)
            if torch.is_tensor(value) and value.ndim >= 4:
                return value
        return None

    if isinstance(model_output, (list, tuple)):
        tensors = [x for x in model_output if torch.is_tensor(x) and x.ndim >= 4]
        if tensors:
            return tensors[-1]

    return None


def validate_segmentation_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: dict,
) -> dict:
    """
    Compute report section 4.2.4 metrics on a labeled validation loader.

    This mirrors the placement in Morph-UNet: metrics are computed in the
    validation/evaluation phase from prediction masks and ground-truth masks.
    """
    eval_cfg = config.get("evaluation", {})
    threshold = eval_cfg.get("threshold", 0.5)
    compute_hausdorff = eval_cfg.get("compute_hausdorff", True)
    amp_enabled = config["training"].get("amp", True)
    print_freq = config["output"].get("print_freq", 50)

    model.eval()
    tracker = MetricTracker()
    evaluated = 0
    skipped_no_target = 0
    skipped_no_output = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            target = get_segmentation_target(batch)
            if target is None:
                skipped_no_target += 1
                continue

            inp = batch["image"].to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            ref = batch.get("template")

            with autocast(enabled=amp_enabled and torch.cuda.is_available()):
                if ref is not None:
                    ref = ref.to(device, non_blocking=True)
                    try:
                        model_output = model(inp, ref, amp=amp_enabled)
                    except TypeError:
                        model_output = model(inp)
                else:
                    model_output = model(inp)

            pred = _extract_segmentation_output(model_output)
            if pred is None:
                skipped_no_output += 1
                continue

            metrics = compute_segmentation_metrics(
                pred,
                target,
                threshold=threshold,
                compute_hausdorff=compute_hausdorff,
            )
            for key, value in metrics.items():
                tracker.meters[key].update(value, inp.size(0))
            evaluated += inp.size(0)

            if batch_idx % print_freq == 0 or batch_idx == len(loader) - 1:
                print(
                    f"[Eval iter {batch_idx:04d}/{len(loader)}] "
                    f"dice={metrics.get('dice', 0.0):.4f} "
                    f"iou={metrics.get('iou', 0.0):.4f} "
                    f"hausdorff={metrics.get('hausdorff', 0.0):.4f} "
                    f"mse={metrics.get('mse', 0.0):.6f} "
                    f"mae={metrics.get('mae', 0.0):.6f}"
                )

    if evaluated == 0:
        if skipped_no_target > 0:
            print("[Eval] No segmentation mask found in batches; skip Dice/IoU/Hausdorff/MSE/MAE.")
        elif skipped_no_output > 0:
            print("[Eval] No segmentation prediction tensor found; skip segmentation metrics.")
        return {}

    return {k: v.global_avg for k, v in tracker.meters.items()}


def save_history_and_figures(config: dict, history: TrainingHistory):
    out_cfg = config["output"]
    output_dir = out_cfg["resolved_output_dir"]
    figures_dir = out_cfg["resolved_figures_dir"]
    exp_name = out_cfg["resolved_experiment_name"]

    history_json = os.path.join(output_dir, "training_history.json")
    history_csv = os.path.join(output_dir, "training_history.csv")
    history.save_json(history_json)
    history.save_csv(history_csv)

    generated = save_training_curves(history.rows, figures_dir=figures_dir, title_prefix=exp_name)
    if generated:
        print(f"[Plot] Saved curves to {figures_dir}")



def main():
    parser = argparse.ArgumentParser(description="MDM pretraining on Windows")
    parser.add_argument("--config", type=str, default="configs/pretrain_mdm_config.json")
    parser.add_argument("--resume", type=str, default="")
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
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Config not found: {args.config}")

    source_config = load_config(args.config)
    experiment_cfg = source_config.get("experiment", {})
    experiment = args.experiment or experiment_cfg.get("active", "innovation1")
    ablations = args.ablate if args.ablate is not None else experiment_cfg.get("ablations", [])
    config = apply_experiment_preset(
        source_config,
        experiment=experiment,
        ablations=ablations,
        stage="pretrain",
    )
    print(f"[Config] Loaded from {args.config} | experiment={experiment} | ablations={ablations}")

    resume_path = args.resume or config.get("misc", {}).get("resume", "")
    seed = config.get("misc", {}).get("seed", 42)
    set_seed(seed)

    device = get_device(verbose=True)
    configure_runtime_parallelism(config)
    print_gpu_memory("startup")

    exp_dirs = ensure_experiment_dirs(config)
    output_dir = exp_dirs["output_dir"]
    log_dir = exp_dirs["log_dir"]
    figures_dir = exp_dirs["figures_dir"]
    checkpoints_dir = exp_dirs["checkpoints_dir"]
    exp_name = exp_dirs["experiment_name"]
    artifacts = ExperimentArtifacts(output_dir, resolved_config=config)

    data_cfg = config["data"]
    print("[Data] Building dataset...")
    dataset_kwargs = dict(
        data_path=data_cfg["data_path"],
        atlas_path=data_cfg.get("atlas_path") or None,
        atlas_dir=data_cfg.get("atlas_dir") or None,
        atlas_min_age=data_cfg.get("atlas_min_age", 21),
        atlas_max_age=data_cfg.get("atlas_max_age", 38),
        atlas_interpolation=data_cfg.get("atlas_interpolation", True),
        crl_tissue_prior=data_cfg.get("crl_tissue_prior", True),
        mask_path=data_cfg.get("mask_path") or None,
        gestational_age_path=data_cfg.get("gestational_age_path") or None,
        default_gestational_age=config.get("loss", {})
        .get("gestational_age_conditioning", {})
        .get("default_age"),
        prob_atlas_path=data_cfg.get("prob_atlas_path") or None,
        tissue_atlas_paths=data_cfg.get("tissue_atlas_paths") or None,
        input_size=config["model"].get("input_size", 64),
        input_preprocessed=data_cfg.get("input_preprocessed", False),
        atlas_preprocessed=data_cfg.get("atlas_preprocessed", False),
    )
    dataset = build_dataset(augment=True, **dataset_kwargs)
    validation_dataset = build_dataset(augment=False, **dataset_kwargs)
    if dataset.file_list != validation_dataset.file_list:
        raise RuntimeError("Pretraining and validation datasets have different file ordering")
    split_indices = get_data_split_indices(
        dataset.file_list,
        data_cfg.get("split", {}),
    )
    train_dataset = Subset(dataset, split_indices["train"])
    val_dataset = Subset(validation_dataset, split_indices["val"])
    batch_size = config["training"].get("batch_size", 1)
    loader = DataLoader(
        train_dataset,
        shuffle=True,
        **data_loader_kwargs(config, batch_size=batch_size, drop_last=True),
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **data_loader_kwargs(config, batch_size=batch_size, drop_last=False),
    )
    print(
        f"[Data] full={len(dataset)} train={len(train_dataset)} "
        f"val={len(val_dataset)} test_reserved={len(split_indices['test'])} "
        f"batches={len(loader)}"
    )

    print("[Model] Building model...")
    model = build_model(config, device)
    official_source = getattr(model, "official_source", None)
    if isinstance(official_source, dict):
        artifacts.write_json("official_source_report.json", official_source)
        print(
            "[Official source] "
            f"{official_source.get('upstream_project', 'unknown')} | "
            f"{official_source.get('source_file', 'unknown')}"
        )
    print_gpu_memory("model_ready")

    optimizer = build_optimizer(model, config)

    amp_enabled = config["training"].get("amp", True)
    scaler = GradScaler() if amp_enabled and torch.cuda.is_available() else None
    print(f"[AMP] {'enabled' if scaler is not None else 'disabled'}")

    start_epoch, best_loss = load_checkpoint(resume_path, model, optimizer, scaler, strict=False)
    tb = TensorBoardLogger(log_dir=log_dir, enabled=True)
    history = TrainingHistory()

    total_epochs = config["training"]["epochs"]
    save_freq = config["output"].get("save_freq", 20)

    print("\n" + "=" * 60)
    print(f"Experiment: {exp_name}")
    print(f"Device: {device}")
    print(f"Model type: {config['model']['model_type']}")
    print(f"Input size: {config['model']['input_size']}^3")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Outputs: {output_dir}")
    print(f"Figures: {figures_dir}")
    print("=" * 60 + "\n")

    train_start = time.time()

    for epoch in range(start_epoch, total_epochs):
        epoch_start = time.time()
        global_step = epoch * len(loader)

        stats = train_one_epoch(
            epoch=epoch,
            model=model,
            loader=loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            config=config,
            tb_logger=tb,
            global_step=global_step,
        )
        seg_stats = {}
        if config.get("evaluation", {}).get("segmentation_metrics", False):
            seg_stats = validate_segmentation_metrics(
                model=model,
                loader=loader,
                device=device,
                config=config,
            )

        epoch_time = time.time() - epoch_start
        total_loss = stats.get("loss", float("inf"))
        is_best = total_loss < best_loss
        if is_best:
            best_loss = total_loss

        elapsed = time.time() - train_start
        remain_sec = elapsed / max(epoch - start_epoch + 1, 1) * (total_epochs - epoch - 1)
        finish_str = time.strftime("%m-%d %H:%M", time.localtime(time.time() + remain_sec))

        print(
            f"[Epoch {epoch:04d}/{total_epochs}] "
            f"loss={total_loss:.4f} best={best_loss:.4f} "
            f"time={epoch_time:.1f}s remain={str(datetime.timedelta(seconds=int(remain_sec)))} "
            f"finish@{finish_str}"
        )
        if seg_stats:
            print(
                f"[Eval {epoch:04d}] "
                f"dice={seg_stats.get('dice', 0.0):.4f} "
                f"iou={seg_stats.get('iou', 0.0):.4f} "
                f"hausdorff={seg_stats.get('hausdorff', 0.0):.4f} "
                f"mse={seg_stats.get('mse', 0.0):.6f} "
                f"mae={seg_stats.get('mae', 0.0):.6f}"
            )

        tb.update(
            head="epoch",
            step=epoch,
            loss=total_loss,
            best_loss=best_loss,
            recon_loss=stats.get("recon_loss", 0.0),
            warp_loss=stats.get("warp_loss", 0.0),
            smooth_loss=stats.get("smooth_loss", 0.0),
            lr=stats.get("lr", 0.0),
            mask_ratio=stats.get("mask_ratio", 0.0),
            recon_scale=stats.get("recon_scale", 1.0),
            deform_scale=stats.get("deform_scale", 1.0),
            epoch_time_sec=epoch_time,
        )
        if seg_stats:
            tb.update(
                head="eval",
                step=epoch,
                dice=seg_stats.get("dice", 0.0),
                iou=seg_stats.get("iou", 0.0),
                hausdorff=seg_stats.get("hausdorff", 0.0),
                mse=seg_stats.get("mse", 0.0),
                mae=seg_stats.get("mae", 0.0),
            )
        tb.flush()

        history.append(
            epoch=epoch,
            loss=total_loss,
            best_loss=best_loss,
            recon_loss=stats.get("recon_loss", 0.0),
            warp_loss=stats.get("warp_loss", 0.0),
            smooth_loss=stats.get("smooth_loss", 0.0),
            lr=stats.get("lr", 0.0),
            mask_ratio=stats.get("mask_ratio", 0.0),
            recon_scale=stats.get("recon_scale", 1.0),
            deform_scale=stats.get("deform_scale", 1.0),
            epoch_time_sec=epoch_time,
            eval_dice=seg_stats.get("dice") if seg_stats else None,
            eval_iou=seg_stats.get("iou") if seg_stats else None,
            eval_hausdorff=seg_stats.get("hausdorff") if seg_stats else None,
            eval_mse=seg_stats.get("mse") if seg_stats else None,
            eval_mae=seg_stats.get("mae") if seg_stats else None,
        )
        artifacts.append_history(history.rows[-1])
        save_history_and_figures(config, history)

        last_path = os.path.join(checkpoints_dir, "last.pth")
        save_checkpoint(last_path, epoch, model, optimizer, best_loss, config, scaler)

        if is_best:
            best_path = os.path.join(checkpoints_dir, "best.pth")
            save_checkpoint(best_path, epoch, model, optimizer, best_loss, config, scaler)
            print(f"[Checkpoint] New best model saved to {best_path}")

        if epoch > 0 and epoch % save_freq == 0:
            periodic_path = os.path.join(checkpoints_dir, f"epoch_{epoch:04d}.pth")
            save_checkpoint(periodic_path, epoch, model, optimizer, best_loss, config, scaler)

        print_gpu_memory(f"epoch {epoch}")

    total_time = time.time() - train_start
    print("\n" + "=" * 60)
    print("Training finished")
    print(f"Total time: {str(datetime.timedelta(seconds=int(total_time)))}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Best checkpoint: {os.path.join(checkpoints_dir, 'best.pth')}")
    print("=" * 60 + "\n")

    save_history_and_figures(config, history)
    best_checkpoint = os.path.join(checkpoints_dir, "best.pth")
    load_checkpoint(best_checkpoint, model, strict=False)
    validation_metrics = evaluate_pretraining(model, val_loader, device, config)
    snapshot_path = export_pretraining_snapshot(
        model, os.path.join(figures_dir, "pretraining_diagnostics_snapshot.npz")
    )
    diagnostic_figure = save_pretraining_diagnostic_figure(
        model, os.path.join(figures_dir, "pretraining_diagnostics.png")
    )
    branch_weight_grid = export_branch_weight_grid(model, figures_dir)
    if branch_weight_grid is not None:
        artifacts.write_json("branch_weight_grid.json", branch_weight_grid)
    artifacts.write_json(
        "metrics.json",
        {
            "stage": "self_supervised_pretraining",
            "method": config.get("pretraining", {}).get("method", "mdm"),
            "best_loss": best_loss,
            "epochs_completed": len(history.rows),
            "best_checkpoint": best_checkpoint,
            "pretext_validation_partition": "FeTA validation only; held-out test remains untouched",
            "pretext_validation_metrics": validation_metrics,
            "diagnostic_snapshot": snapshot_path,
            "diagnostic_figure": diagnostic_figure,
            "branch_weight_grid": branch_weight_grid,
        },
    )
    tb.close()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
