"""
utils/misc.py
杂项工具函数

包含:
  - 随机种子固定
  - GPU显存检查（针对 MX450）
  - Checkpoint 保存 / 加载
  - 模型参数统计
"""
import os
import random
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ─── 随机种子 ─────────────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    """固定所有随机源，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # 牺牲一点速度换取确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─── GPU 信息 ─────────────────────────────────────────────────────────────────
def get_device(verbose: bool = True) -> torch.device:
    """
    自动选择设备。
    优先使用 CUDA (MX450)，不可用则降级到 CPU。
    """
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        if verbose:
            props = torch.cuda.get_device_properties(0)
            total_mb = props.total_memory / 1024 ** 2
            print(
                f"[GPU] 使用: {props.name} | "
                f"显存: {total_mb:.0f} MB | "
                f"CUDA {torch.version.cuda}"
            )
            # MX450 约 2GB，提前预警
            if total_mb < 3000:
                print(
                    f"[警告] 显存较少 ({total_mb:.0f} MB)。\n"
                    f"  建议在配置文件中:\n"
                    f"  - 将 input_size 设为 64（不要超过96）\n"
                    f"  - 将 batch_size 设为 1\n"
                    f"  - 开启 amp=true（FP16混合精度）\n"
                    f"  - 使用 unet（而非 unet3d）"
                )
    else:
        device = torch.device("cpu")
        if verbose:
            print("[GPU] CUDA 不可用，使用 CPU（训练速度会很慢）")
    return device


def print_gpu_memory(tag: str = ""):
    """打印当前 GPU 显存占用"""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated(0) / 1024 ** 2
        reserved = torch.cuda.memory_reserved(0) / 1024 ** 2
        print(f"[显存{' - ' + tag if tag else ''}] "
              f"已分配: {alloc:.1f}MB / 已预留: {reserved:.1f}MB")


# ─── 模型统计 ─────────────────────────────────────────────────────────────────
def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    返回 (总参数量, 可训练参数量)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(model: nn.Module, model_name: str = "Model"):
    total, trainable = count_parameters(model)
    print(
        f"[{model_name}] "
        f"总参数: {total / 1e6:.2f}M | "
        f"可训练: {trainable / 1e6:.2f}M"
    )


# ─── Checkpoint ──────────────────────────────────────────────────────────────
def save_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    optimizer,
    best_loss: float,
    config: dict,
    scaler=None,
):
    """
    保存训练 checkpoint

    保存内容:
        - epoch
        - model state_dict（含MDM config）
        - optimizer state_dict
        - best_loss
        - config（来自JSON）
        - scaler state（AMP）
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    state = {
        "epoch": epoch,
        "model": model.state_dict_with_config()
                 if hasattr(model, "state_dict_with_config")
                 else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_loss": best_loss,
        "config": config,
    }
    if scaler is not None:
        state["scaler"] = scaler.state_dict()

    torch.save(state, path)
    print(f"[Checkpoint] 保存到: {path}  (epoch={epoch}, best_loss={best_loss:.4f})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer=None,
    scaler=None,
    strict: bool = False,
) -> Tuple[int, float]:
    """
    加载 checkpoint

    返回: (start_epoch, best_loss)
    """
    if not path or not os.path.isfile(path):
        print(f"[Checkpoint] 未找到 checkpoint，从头开始训练")
        return 0, float("inf")

    print(f"[Checkpoint] 从 {path} 恢复...")
    # 加载到 CPU 再转移到 GPU，避免 OOM
    ckpt = torch.load(path, map_location="cpu")

    # 加载模型权重
    if hasattr(model, "load_state_dict_with_config"):
        model.load_state_dict_with_config(ckpt["model"], strict=strict)
    else:
        model.load_state_dict(ckpt["model"], strict=strict)

    # 加载优化器状态
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    # 加载 AMP scaler 状态
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])

    start_epoch = ckpt.get("epoch", 0) + 1
    best_loss = ckpt.get("best_loss", float("inf"))
    print(f"[Checkpoint] 从 epoch {start_epoch} 继续，best_loss={best_loss:.4f}")
    return start_epoch, best_loss
