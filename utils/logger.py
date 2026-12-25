"""
utils/logger.py
训练日志工具

包含:
  - TensorBoardLogger: 封装 SummaryWriter
  - MetricTracker:  平滑记录多个指标的均值
  - AverageMeter:   单个指标的滑动平均
"""
import os
import time
from collections import defaultdict, deque
from typing import Dict, Optional

import torch


# ─── AverageMeter ─────────────────────────────────────────────────────────────
class AverageMeter:
    """跟踪一个标量指标的近期均值（滑动窗口）和全局均值"""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.reset()

    def reset(self):
        self._deque: deque = deque(maxlen=self.window_size)
        self._total: float = 0.0
        self._count: int = 0

    def update(self, value: float, n: int = 1):
        self._deque.append(value)
        self._total += value * n
        self._count += n

    @property
    def avg(self) -> float:
        """近期滑动窗口均值"""
        return sum(self._deque) / max(len(self._deque), 1)

    @property
    def global_avg(self) -> float:
        """全局均值"""
        return self._total / max(self._count, 1)

    def __str__(self) -> str:
        return f"{self.avg:.4f} (global={self.global_avg:.4f})"


# ─── MetricTracker ────────────────────────────────────────────────────────────
class MetricTracker:
    """多指标追踪器"""

    def __init__(self, delimiter: str = "  "):
        self.delimiter = delimiter
        self.meters: Dict[str, AverageMeter] = defaultdict(AverageMeter)

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            self.meters[k].update(v)

    def __str__(self) -> str:
        parts = [f"{k}: {v.avg:.4f}" for k, v in self.meters.items()]
        return self.delimiter.join(parts)

    def log_every(self, total_iters: int, data_iter, print_freq: int, header: str = ""):
        """
        迭代并定期打印指标，兼容原版 log_every 接口

        用法:
            for batch in tracker.log_every(len(loader), loader, 50, 'Epoch 0:'):
                ...
        """
        start_time = time.time()
        iter_time = AverageMeter()
        data_time = AverageMeter()

        i = 0
        end = time.time()
        for obj in data_iter:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)

            if i % print_freq == 0 or i == total_iters - 1:
                eta_sec = iter_time.avg * (total_iters - i)
                eta_str = _seconds_to_str(eta_sec)
                print(
                    f"{header} [{i}/{total_iters}]  "
                    f"eta: {eta_str}  "
                    f"{str(self)}  "
                    f"iter_time: {iter_time.avg:.3f}s  "
                    f"data_time: {data_time.avg:.3f}s"
                )
            i += 1
            end = time.time()

        total_time = time.time() - start_time
        print(f"{header} 总耗时: {_seconds_to_str(total_time)} "
              f"({total_time / max(total_iters, 1):.4f}s/iter)")


# ─── TensorBoardLogger ────────────────────────────────────────────────────────
class TensorBoardLogger:
    """
    轻量级 TensorBoard 封装

    用法:
        tb = TensorBoardLogger(log_dir="./logs")
        tb.update(loss=0.5, lr=1e-4, head="train")
        tb.set_step()   # step += 1
    """

    def __init__(self, log_dir: str, enabled: bool = True):
        self.enabled = enabled
        self._step = 0
        self._writer = None

        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                os.makedirs(log_dir, exist_ok=True)
                self._writer = SummaryWriter(log_dir=log_dir)
                print(f"[TensorBoard] 日志保存至: {log_dir}")
                print(f"[TensorBoard] 查看: tensorboard --logdir {log_dir}")
            except ImportError:
                print("[警告] tensorboard 未安装，跳过日志记录。"
                      "运行: pip install tensorboard")
                self.enabled = False

    def set_step(self, step: Optional[int] = None):
        if step is not None:
            self._step = step
        else:
            self._step += 1

    def update(self, head: str = "train", step: Optional[int] = None, **kwargs):
        if not self.enabled or self._writer is None:
            return
        s = step if step is not None else self._step
        for k, v in kwargs.items():
            tag = f"{head}/{k}"
            self._writer.add_scalar(tag, v, global_step=s)

    def flush(self):
        if self._writer:
            self._writer.flush()

    def close(self):
        if self._writer:
            self._writer.close()


# ─── 辅助函数 ─────────────────────────────────────────────────────────────────
def _seconds_to_str(secs: float) -> str:
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = int(secs % 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    elif m > 0:
        return f"{m}m{s:02d}s"
    else:
        return f"{s}s"
