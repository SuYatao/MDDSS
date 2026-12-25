# 对比算法代码边界

## 主创新点一：自监督预训练对比

- `pretraining/autoencoder3d.py`：不掩膜的普通三维自编码器。
- `pretraining/mae3d.py`：体素随机掩膜的受控 3D MAE。
- `pretraining/simmim3d.py`：块状掩膜的受控 3D SimMIM。
- `pretraining/models_genesis_adapter.py`：直接读取项目内 Models Genesis 官方扰动源码，并以较少的局部打乱块和 Bezier 采样点完成单卡轻量适配。
- `pretraining/transvw_adapter.py`：直接读取项目内 TransVW 官方四类扰动源码，使用 FeTA 空间视觉词完成轻量联合重建与分类。
- `pretraining/moco3d.py`：直接读取项目内 3D MoCo-v3 官方动量编码器、投影头及对称对比损失，以公共三维卷积骨干完成轻量适配。
- `pretraining/pretraining_factory.py`：统一选择入口。

上述预训练对比均使用与本文 MDM 相同的轻量编码器容量，以控制骨干网络差异。Models Genesis、TransVW 和 3D MoCo-v3 的核心算法直接读取项目根目录中的官方源码，但训练数据改为 FeTA、模型骨干改为公共轻量骨干，因此论文中应表述为“官方源码轻量适配”，不能表述为“官方原始规模完全复现”。Models Genesis 与 TransVW 的许可证仅允许学术及非商业研究；MoCo-v3 仓库采用 CC BY-NC 4.0，使用和分发时须保留原仓库许可证。
