"""
models/unet_encoder.py
轻量级3D UNet编码器 - 适合MX450等入门级GPU
默认通道: [16, 32, 64, 128]
下采样率: 8x (3次 stride=2 下采样)
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn



class ConvBlock3D(nn.Module):
    """3D卷积块: Conv3D + InstanceNorm3D + LeakyReLU"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride,
                      padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock3D(nn.Module):
    """残差块: 两个ConvBlock + 跳跃连接"""

    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock3D(ch, ch, stride=1),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(ch, affine=True),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class UNetEncoder(nn.Module):
    """
    轻量级3D UNet编码器 (适合MX450)

    输入: (B, 1, IS, IS, IS)
    输出 (hierarchical=True): 从细粒度到粗粒度的特征图列表
      - [stage1_feat, stage2_feat, stage3_feat, bottleneck_feat]
      - 对应分辨率: [IS, IS/2, IS/4, IS/8]

    下采样率: 8 (3次stride=2)
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: List[int] = None,
        input_size: int = 64,
    ):
        super().__init__()
        if channels is None:
            channels = [16, 32, 64, 128]

        self._channels = channels
        self._input_size = input_size
        self._downsample_ratio = 2 ** (len(channels) - 1)  # 8x for 4 stages

        # Stage 0: 不下采样，提取浅层特征 (IS → IS)
        self.stage0 = nn.Sequential(
            ConvBlock3D(in_channels, channels[0], stride=1),
            ResBlock3D(channels[0]),
        )

        # Stage 1~N-1: 每个stage下采样2x
        self.down_stages = nn.ModuleList()
        for i in range(1, len(channels)):
            stage = nn.Sequential(
                ConvBlock3D(channels[i - 1], channels[i], stride=2),
                ResBlock3D(channels[i]),
            )
            self.down_stages.append(stage)

    def get_downsample_ratio(self) -> int:
        return self._downsample_ratio

    def get_feature_map_channels(self) -> List[int]:
        """从细粒度到粗粒度"""
        return list(self._channels)

    def forward(
        self,
        x: torch.Tensor,
        hierarchical: bool = False,
        tissue_prior: Optional[torch.Tensor] = None,
    ):
        features = [self.stage0(x)]
        for stage in self.down_stages:
            features.append(stage(features[-1]))
        return features if hierarchical else features[-1]



def build_unet_encoder(
    input_size: int = 64,
    channels: List[int] = None,
) -> "UNetEncoder":
    if channels is None:
        channels = [16, 32, 64, 128]
    return UNetEncoder(
        in_channels=1,
        channels=channels,
        input_size=input_size,
    )
