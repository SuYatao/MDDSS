"""Reproducible presets for innovation comparison and ablation experiments."""

import copy
from typing import Dict, Iterable


EXPERIMENTS = ("baseline", "innovation1")
ABLATIONS = (
    "i1_no_ga",
    "i1_no_tissue_reg",
    "i1_no_curriculum",
    "i1_no_trusted_augmentation",
)


def _set_innovation1(config: Dict, enabled: bool) -> None:
    loss_cfg = config.setdefault("loss", {})
    training_cfg = config.setdefault("training", {})
    loss_cfg.setdefault("gestational_age_conditioning", {})["enabled"] = enabled
    loss_cfg.setdefault("multi_tissue_adaptive_regularization", {})["enabled"] = enabled
    curriculum_cfg = training_cfg.setdefault("mask_curriculum", {})
    curriculum_cfg["enabled"] = enabled
    curriculum_cfg["tissue_guided"] = enabled
    trusted_cfg = config.setdefault("innovation1", {}).setdefault(
        "trusted_deformation_augmentation", {}
    )
    trusted_cfg["enabled"] = enabled


def apply_experiment_preset(
    config: Dict,
    experiment: str = "innovation1",
    ablations: Iterable[str] = (),
    stage: str = "pretrain",
) -> Dict:
    """Return an isolated config for a named comparison/ablation experiment.

    ``stage`` is either ``pretrain`` or ``segmentation``.  The preset never
    rewrites ``segmentation.pretrained_mdm`` so JSON can fully control which
    fixed checkpoint is used for a fair comparison.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{experiment}'. Choices: {', '.join(EXPERIMENTS)}")
    unknown = set(ablations).difference(ABLATIONS)
    if unknown:
        raise ValueError(f"Unknown ablation(s): {', '.join(sorted(unknown))}")
    if stage not in {"pretrain", "segmentation"}:
        raise ValueError("stage must be 'pretrain' or 'segmentation'")

    resolved = copy.deepcopy(config)
    _set_innovation1(resolved, experiment == "innovation1")

    for ablation in ablations:
        if ablation == "i1_no_ga":
            resolved["loss"]["gestational_age_conditioning"]["enabled"] = False
        elif ablation == "i1_no_tissue_reg":
            resolved["loss"]["multi_tissue_adaptive_regularization"]["enabled"] = False
        elif ablation == "i1_no_curriculum":
            resolved["training"]["mask_curriculum"]["enabled"] = False
            resolved["training"]["mask_curriculum"]["tissue_guided"] = False
        elif ablation == "i1_no_trusted_augmentation":
            resolved["innovation1"]["trusted_deformation_augmentation"]["enabled"] = False
    ablation_suffix = "" if not ablations else "_" + "_".join(sorted(ablations))
    output_cfg = resolved.setdefault("output", {})
    output_cfg["experiment_name"] = f"mdm_{experiment}{ablation_suffix}"
    output_cfg["segmentation_experiment_name"] = f"seg_{experiment}{ablation_suffix}"
    resolved.setdefault("experiment", {})["name"] = experiment
    resolved["experiment"]["ablations"] = sorted(ablations)
    resolved["experiment"]["stage"] = stage
    return resolved
