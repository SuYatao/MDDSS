"""
utils/lr_control.py
学习率与权重衰减调度

策略:
  1. Warmup: 线性从 min_lr 爬升到 max_lr
  2. Cosine decay: 从 max_lr 余弦衰减到 min_lr
"""
import math
from typing import List, Tuple


def cosine_annealing(
    current_step: int,
    total_steps: int,
    warmup_steps: int,
    max_val: float,
    min_val: float,
) -> float:
    """
    带Warmup的余弦退火调度

    参数:
        current_step: 当前全局step
        total_steps:  总step数
        warmup_steps: 预热step数
        max_val:      峰值（预热结束时）
        min_val:      最小值（训练结束时）
    """
    if current_step < warmup_steps:
        # 线性预热
        return min_val + (max_val - min_val) * current_step / max(1, warmup_steps)

    progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_val + (max_val - min_val) * cosine


def update_lr_wd(
    optimizer,
    base_lr: float,
    min_lr: float,
    base_wd: float,
    min_wd: float,
    current_step: int,
    warmup_steps: int,
    total_steps: int,
) -> Tuple[float, float, float, float]:
    """
    更新优化器中所有参数组的学习率和权重衰减

    返回: (min_lr_actual, max_lr_actual, min_wd_actual, max_wd_actual)
    """
    cur_lr = cosine_annealing(
        current_step, total_steps, warmup_steps, base_lr, min_lr
    )
    cur_wd = cosine_annealing(
        current_step, total_steps, warmup_steps, base_wd, min_wd
    )

    for pg in optimizer.param_groups:
        pg["lr"] = cur_lr
        # 对于 no_weight_decay 组，不设置权重衰减
        if pg.get("weight_decay", 0.0) != 0.0:
            pg["weight_decay"] = cur_wd

    return min_lr, cur_lr, min_wd, cur_wd


def get_param_groups(
    model,
    no_decay_keys: Tuple[str, ...] = ("bias", "norm", "bn"),
) -> List[dict]:
    """
    将模型参数分为两组:
      - decay 组: 应用权重衰减（如线性层、卷积层的weight）
      - no_decay 组: 不应用权重衰减（如bias、归一化层参数）
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 参数名包含关键词，或维度为1（如bias），不做weight decay
        if param.ndim == 1 or any(k in name for k in no_decay_keys):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay_apply": True},
        {"params": no_decay_params, "weight_decay": 0.0, "weight_decay_apply": False},
    ]
