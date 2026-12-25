"""
decoder.py
3D UNet 解码器

接收来自编码器的分层特征图（从粗到细），
通过上采样+跳跃连接逐步恢复分辨率，
最终输出与输入等分辨率的特征图。

输出通道由 enc_channels[0] 决定 (最细粒度的通道数)。
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.distributions.normal import Normal



class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDecoder(nn.Module):
    """
    3D UNet 解码器

    参数:
        enc_channels: 编码器各层通道数，从细到粗，如 [16,32,64,128]
                      解码器会按粗→细方向逐层上采样并融合
        out_channels: 最终输出通道数 (MDM 会在外部再接 proj_intensity/proj_warp)
    """

    def __init__(
        self,
        enc_channels: List[int] = None,
        out_channels: int = 32,
    ):
        super().__init__()
        if enc_channels is None:
            enc_channels = [16, 32, 64, 128]

        # 从粗到细: [128, 64, 32, 16]
        dec_channels = list(reversed(enc_channels))
        self.width = dec_channels  # 供 MDM.get_config() 使用

        # 上采样层：粗粒度 → 细粒度
        # up[i]: dec_channels[i] → dec_channels[i+1]
        self.up_layers = nn.ModuleList()
        for i in range(len(dec_channels) - 1):
            self.up_layers.append(
                nn.ConvTranspose3d(
                    dec_channels[i], dec_channels[i + 1],
                    kernel_size=2, stride=2, bias=False,
                )
            )

        # 融合卷积块：concat后通道数翻倍 → 目标通道数
        # fuse[i]: dec_channels[i+1]*2 → dec_channels[i+1]
        self.fuse_blocks = nn.ModuleList()
        for i in range(len(dec_channels) - 1):
            in_ch = dec_channels[i + 1] * 2   # skip + upsampled
            out_ch = dec_channels[i + 1]
            self.fuse_blocks.append(
                nn.Sequential(
                    ConvBlock3D(in_ch, out_ch),
                    ConvBlock3D(out_ch, out_ch),
                )
            )


        # 最终输出投影（可选）
        # MDM 在外部直接用最细粒度特征，不需要此层
        # 保留以便独立测试
        final_ch = dec_channels[-1]
        self.proj = nn.Conv3d(
            final_ch, out_channels,
            kernel_size=1, stride=1, bias=True,
        )
        # 小权重初始化（来自原版，避免形变场过大）
        nn.init.normal_(self.proj.weight, mean=0, std=1e-5)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        to_dec: List[torch.Tensor],
        return_stages: bool = False,
        tissue_prior: Optional[torch.Tensor] = None,
    ):
        """
        参数:
            to_dec: 分层特征图列表，顺序为 粗→细
                    to_dec[0] = 最小空间分辨率 (瓶颈)
                    to_dec[-1] = 最大空间分辨率 (最细)
        返回:
            最细粒度的融合特征图
        """
        x = to_dec[0]  # 从瓶颈开始

        stage_features = []
        for i, (up, fuse) in enumerate(zip(self.up_layers, self.fuse_blocks)):
            x = up(x)                       # 上采样
            if i + 1 < len(to_dec):
                skip = to_dec[i + 1]        # 跳跃连接
                # 处理尺寸不整除导致的差1像素问题
                if x.shape != skip.shape:
                    x = nn.functional.interpolate(
                        x, size=skip.shape[2:],
                        mode="trilinear", align_corners=False,
                    )
                x = torch.cat([x, skip], dim=1)  # concat
            x = fuse(x)                     # 融合
            stage_features.append(x)

        if return_stages:
            return x, stage_features

        return x  # 最细粒度特征，MDM 会在外部做 proj_intensity / proj_warp

# ─── 独立测试 ───────────────────────────────────────────────────────────────
@torch.no_grad()
def _test_decoder():
    enc_ch = [16, 32, 64, 128]   # unet 模式
    dec = UNetDecoder(enc_channels=enc_ch).cuda()

    # 模拟编码器输出（粗→细顺序）
    to_dec = [
        torch.randn(1, 128, 8, 8, 8).cuda(),
        torch.randn(1, 64, 16, 16, 16).cuda(),
        torch.randn(1, 32, 32, 32, 32).cuda(),
        torch.randn(1, 16, 64, 64, 64).cuda(),
    ]
    out = dec(to_dec)
    print(f"decoder output shape: {out.shape}")  # expect (1, 16, 64, 64, 64)


if __name__ == "__main__":
    _test_decoder()
