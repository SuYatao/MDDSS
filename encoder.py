"""
encoder.py
DenseEncoder 封装层 - 将底层CNN包装成统一接口

接口要求:
    - cnn.get_downsample_ratio() -> int
    - cnn.get_feature_map_channels() -> List[int]  (细 → 粗)
    - cnn.forward(x, hierarchical=True) -> List[Tensor]  (细 → 粗)
"""
import torch
import torch.nn as nn

# 全局变量: MDM 在mask时通过此变量通知编码器当前激活的patch
_cur_active = None


class DenseEncoder(nn.Module):
    """
    通用Dense编码器封装

    将任意满足接口的CNN编码器包装成统一格式，
    供 MDM 框架使用。
    """

    def __init__(self, cnn: nn.Module, input_size: int):
        super().__init__()
        self.sp_cnn = cnn
        self.input_size = input_size
        self.downsample_ratio = cnn.get_downsample_ratio()
        self.enc_feat_map_chs = cnn.get_feature_map_channels()

    def forward(
        self,
        x: torch.Tensor,
        tissue_prior: torch.Tensor = None,
    ):
        """
        返回分层特征图列表，顺序为 细粒度 → 粗粒度
        (MDM中会调用 .reverse() 变为 粗 → 细)
        """
        return self.sp_cnn(
            x,
            hierarchical=True,
            tissue_prior=tissue_prior,
        )
