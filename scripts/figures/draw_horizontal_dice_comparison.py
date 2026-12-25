"""重绘九种方法的五折平均 Dice 水平柱状图。

在项目根目录运行
    python scripts/figures/draw_horizontal_dice_comparison.py

依赖安装
    python -m pip install -r scripts/figures/requirements.txt

输入为已有的五折汇总数据，误差线表示五个折均值的样本标准差。
默认输出宽约 8.5 cm 的单栏图，中文宋体，英文和数字新罗马字体。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment
from figure_fonts import load_font


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "assets/figures/nine_methods_fivefold_dice.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/reproduction/figures/horizontal_dice_comparison"
OUTPUT_NAME = "single_column_horizontal_mddss_no_grid"

# CSV 中的方法名称与图中的两行显示标签一一对应。
DISPLAY_LABELS = {
    "完整方法": ("MDDSS (Ours)", None),
    "3D MAE": ("3D MAE", None),
    "TransVW（轻量）": ("TransVW", "轻量化"),
    "基础 MDM": ("基础", "MDM"),
    "3D SimMIM": ("3D SimMIM", None),
    "3D Autoencoder": ("3D Autoencoder", None),
    "Models Genesis（轻量）": ("Models Genesis", "轻量化"),
    "3D MoCo（轻量）": ("3D MoCo", "轻量化"),
    "随机初始化": ("随机初始化", None),
}

# 尺寸单位是英寸。当前图宽 8.509 cm，高 6.477 cm。
FIGURE_SIZE = (3.35, 2.55)
AXIS_MIN = 69
AXIS_MAX = 80
X_TICKS = [70, 72, 74, 76, 78, 80]
ROW_SPACING = 0.55
BAR_HEIGHT = 0.28 * 2.30 / 2.55
LABEL_LINE_OFFSET = 0.12

# 字号单位是磅，可以在这里修改。
METHOD_FONT_SIZE = 5.7
SECONDARY_FONT_SIZE = 5.3
NUMBER_FONT_SIZE = 5.0
TICK_FONT_SIZE = 6.0
AXIS_FONT_SIZE = 7.0
OURS_COLOR = "#1a6b52"
OTHER_COLOR = "#a9bed0"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="五折汇总 CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="图片输出目录")
    parser.add_argument("--font-dir", type=Path, default=PROJECT_ROOT / "assets/fonts",
                        help="含 simsun.ttc 和 times.ttf 的字体目录")
    parser.add_argument("--dpi", type=int, default=600, help="PNG 分辨率，默认 600")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi 必须大于 0")
    return args


def load_data(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["方法"] for row in rows]
    if len(names) != len(DISPLAY_LABELS) or set(names) != set(DISPLAY_LABELS):
        raise ValueError("CSV 应包含 DISPLAY_LABELS 中的九种方法，每种方法一行")
    means = np.array([float(row["五折平均Dice/%"]) for row in rows])
    deviations = np.array([float(row["折间标准差/百分点"]) for row in rows])
    if not np.isfinite(means).all() or not np.isfinite(deviations).all():
        raise ValueError("均值和标准差必须全部是有限数值")
    if (means < 0).any() or (means > 100).any() or (deviations < 0).any():
        raise ValueError("Dice 均值应在 0～100 之间，标准差应大于或等于 0")
    return names, means, deviations


def draw_figure(names, means, deviations, chinese_font, english_font):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    figure.subplots_adjust(left=0.40, right=0.94, top=0.96, bottom=0.19)
    positions = np.arange(len(names)) * ROW_SPACING
    colors = [OURS_COLOR if name == "完整方法" else OTHER_COLOR for name in names]

    # 横轴从 69% 开始，柱端和误差线使用实际的五折均值与标准差。
    axis.barh(
        positions, means - AXIS_MIN, left=AXIS_MIN, height=BAR_HEIGHT,
        color=colors, edgecolor="#617780", linewidth=0.35,
    )
    axis.errorbar(
        means, positions, xerr=deviations, fmt="none",
        ecolor="#444444", elinewidth=0.55, capsize=1.2,
    )
    for position, mean, deviation in zip(positions, means, deviations):
        axis.text(
            mean + deviation + 0.12, position, f"{mean:.2f}",
            va="center", ha="left", fontproperties=english_font, fontsize=NUMBER_FONT_SIZE,
        )

    for position, name in zip(positions, names):
        first, second = DISPLAY_LABELS[name]
        first_font = chinese_font if first in {"基础", "随机初始化"} else english_font
        if second:
            second_font = chinese_font if second == "轻量化" else english_font
            second_size = SECONDARY_FONT_SIZE if second == "轻量化" else METHOD_FONT_SIZE
            axis.text(
                -0.025, position - LABEL_LINE_OFFSET, first,
                transform=axis.get_yaxis_transform(), ha="right", va="center",
                fontproperties=first_font, fontsize=METHOD_FONT_SIZE, clip_on=False,
            )
            axis.text(
                -0.025, position + LABEL_LINE_OFFSET, second,
                transform=axis.get_yaxis_transform(), ha="right", va="center",
                fontproperties=second_font, fontsize=second_size, clip_on=False,
            )
        else:
            axis.text(
                -0.025, position, first,
                transform=axis.get_yaxis_transform(), ha="right", va="center",
                fontproperties=first_font, fontsize=METHOD_FONT_SIZE, clip_on=False,
            )

    axis.set_xlim(AXIS_MIN, AXIS_MAX)
    axis.set_xticks(X_TICKS)
    axis.set_yticks(positions)
    axis.set_yticklabels([])
    axis.set_ylim(positions[-1] + 0.31, -0.31)
    axis.set_xlabel("Mean Dice / %", fontproperties=english_font, fontsize=AXIS_FONT_SIZE, labelpad=4)
    axis.tick_params(length=2, pad=2, width=0.8)
    for tick in axis.get_xticklabels():
        tick.set_fontproperties(english_font)
        tick.set_fontsize(TICK_FONT_SIZE)
    axis.grid(False, which="both", axis="both")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    return figure


def main():
    args = parse_args()
    names, means, deviations = load_data(args.data)
    chinese_font = load_font(args.font_dir, "simsun.ttc", "SimSun", size=METHOD_FONT_SIZE)
    english_font = load_font(args.font_dir, "times.ttf", "Times New Roman", size=METHOD_FONT_SIZE)
    plt.rcParams.update({
        "font.family": [english_font.get_name(), chinese_font.get_name()],
        "font.serif": [english_font.get_name(), chinese_font.get_name()],
        "font.size": METHOD_FONT_SIZE,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "savefig.facecolor": "white",
    })
    figure = draw_figure(names, means, deviations, chinese_font, english_font)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        figure.canvas.draw()
        require_matplotlib_panel_alignment(
            figure, json_out=args.output_dir / (OUTPUT_NAME + ".alignment.json"), strict=True,
        )
        for extension in ("png", "svg", "pdf"):
            path = args.output_dir / (OUTPUT_NAME + "." + extension)
            figure.savefig(str(path), dpi=args.dpi)
            print("Saved " + str(path.resolve()))
    finally:
        plt.close(figure)


if __name__ == "__main__":
    main()
