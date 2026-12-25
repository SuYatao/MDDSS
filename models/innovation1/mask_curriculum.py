"""Low-to-high tissue-guided masking curriculum for self-supervised pretraining."""

import math


def get_curriculum_mask_ratio(config: dict, current_step: int, total_steps: int) -> float:
    model_cfg = config["model"]
    mask_cfg = config.get("training", {}).get("mask_curriculum", {})
    base_ratio = float(model_cfg.get("mask_ratio", 0.6))
    if not mask_cfg.get("enabled", False):
        return base_ratio
    start_ratio = float(mask_cfg.get("start_ratio", 0.35))
    end_ratio = float(mask_cfg.get("end_ratio", base_ratio))
    ramp_fraction = float(mask_cfg.get("ramp_fraction", 0.7))
    ramp_steps = max(1, int(total_steps * min(max(ramp_fraction, 0.0), 1.0)))
    progress = min(max(current_step / ramp_steps, 0.0), 1.0)
    if str(mask_cfg.get("schedule", "linear")).lower() == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * progress)
    return start_ratio + (end_ratio - start_ratio) * progress
