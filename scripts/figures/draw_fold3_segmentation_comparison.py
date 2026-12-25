"""重绘第三折 sub-041 的九种方法、七类组织分割对比图。

在项目根目录运行
    python scripts/figures/draw_fold3_segmentation_comparison.py

依赖安装
    python -m pip install -r scripts/figures/requirements.txt

素材来自当前对比图中已导出的 99 张显示切片。程序读取这些切片进行
排版，可修改下方的标签、字号和间距，并输出 PNG、SVG、PDF。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment
from figure_fonts import load_font


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = PROJECT_ROOT / "assets/figures/fold3_sub041_comparison_tiles.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/reproduction/figures/fold3_segmentation_comparison"
OUTPUT_NAME = "fold3_sub041_nine_methods_extra_axial_csf"

# 顶部列名，依次对应素材中的 11 列。
METHOD_LABELS = [
    "MRI", "人工标签", "随机初始化", "3D AE", "3D MAE", "3D SimMIM",
    "Models Genesis", "TransVW", "3D MoCo", "基础 MDM", "MDDSS (Ours)",
]

# 前两行是整体分割对比，后七行是逐组织对比。
ROW_LABELS = [
    "轴位", "冠状位", "轴外脑脊液", "皮层灰质", "白质", "脑室",
    "小脑", "深部灰质", "脑干",
]
TISSUE_COLORS = [
    "#555555", "#dddddd", "#999999", "#ffffff",
    "#777777", "#bbbbbb", "#333333",
]

# 尺寸单位是英寸，字号单位是磅。300 dpi 时输出 7500 × 6600 像素。
FIGURE_SIZE = (25, 22)
LABEL_FONT_SIZE = 24
ROW_FONT_SIZE = 27
PANEL_FONT_SIZE = 33
STAR_FONT_SIZE = 20
COLUMN_GAP = 0.035
ROW_GAP = 0.10
PANEL_LABEL_X = 0.041
PANEL_LABEL_DOWNWARD_OFFSET = 0.020


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS,
                        help="99 张切片的 NPZ 素材文件")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="图片输出目录")
    parser.add_argument("--font-dir", type=Path,
                        default=PROJECT_ROOT / "assets/fonts",
                        help="含 simsun.ttc、times.ttf、timesbd.ttf 的字体目录")
    parser.add_argument("--dpi", type=int, default=300, help="PNG 分辨率，默认 300")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi 必须大于 0")
    return args


def load_tiles(path):
    if not path.is_file():
        raise FileNotFoundError("找不到图像素材文件，请保留项目中的素材文件\n" + str(path))
    with np.load(str(path), allow_pickle=False) as archive:
        tiles = archive["tiles"]
        metadata = json.loads(str(archive["metadata"].item()))
    if tiles.ndim != 5 or tiles.shape[:2] != (9, 11) or tiles.shape[-1] != 4:
        raise ValueError("素材应包含 9 行、11 列的 RGBA 切片")
    if tiles.dtype != np.uint8 or min(tiles.shape[2:4]) <= 0:
        raise ValueError("切片必须为非空的 uint8 图像")
    if metadata["case_id"] != "sub-041" or metadata["fold"] != 3:
        raise ValueError("本图使用第三折 sub-041 的切片，请核对素材文件")
    return tiles


def add_header(axis, box):
    annotation = AnnotationBbox(
        box, (0.5, 1.025), xycoords="axes fraction",
        box_alignment=(0.5, 0), frameon=False, pad=0, annotation_clip=False,
    )
    axis.add_artist(annotation)


def draw_figure(tiles, chinese_font, english_font, bold_font):
    figure, axes = plt.subplots(9, 11, figsize=FIGURE_SIZE)
    figure.subplots_adjust(
        left=0.08, right=0.99, top=0.945, bottom=0.08,
        wspace=COLUMN_GAP, hspace=ROW_GAP,
    )
    for row in range(9):
        for column in range(11):
            # 素材已保存为最终显示方向，直接显示即可。
            axes[row, column].imshow(tiles[row, column], interpolation="nearest", aspect="auto")
            axes[row, column].set_axis_off()

    for column, title in enumerate(METHOD_LABELS):
        axis = axes[0, column]
        if column in (6, 7, 8):
            name = TextArea(title, textprops={"fontproperties": english_font})
            qualifier = TextArea("（轻量化）", textprops={"fontproperties": chinese_font})
            add_header(axis, VPacker(children=[name, qualifier], align="center", pad=0, sep=2))
        elif column == 9:
            chinese = TextArea("基础 ", textprops={"fontproperties": chinese_font})
            english = TextArea("MDM", textprops={"fontproperties": english_font})
            add_header(axis, HPacker(children=[chinese, english], align="baseline", pad=0, sep=0))
        elif column == 10:
            star = TextArea("★", textprops={
                "fontproperties": chinese_font, "fontsize": STAR_FONT_SIZE,
            })
            name = TextArea("MDDSS", textprops={"fontproperties": bold_font})
            qualifier = TextArea("(Ours)", textprops={"fontproperties": bold_font})
            first_line = HPacker(children=[star, name], align="baseline", pad=0, sep=2)
            add_header(axis, VPacker(
                children=[first_line, qualifier], align="center", pad=0, sep=2,
            ))
        else:
            font = english_font if title.isascii() else chinese_font
            axis.text(
                0.5, 1.025, title, transform=axis.transAxes,
                ha="center", va="bottom", fontproperties=font, clip_on=False,
            )

    for row, title in enumerate(ROW_LABELS):
        axes[row, 0].text(
            -0.11, 0.5, title, transform=axes[row, 0].transAxes,
            ha="center", va="center", rotation=90,
            fontproperties=chinese_font, fontsize=ROW_FONT_SIZE, clip_on=False,
        )

    for row, panel_label in [(0, "(a)"), (2, "(b)")]:
        y = axes[row, 0].get_position().y1 - PANEL_LABEL_DOWNWARD_OFFSET
        figure.text(
            PANEL_LABEL_X, y, panel_label, ha="left", va="baseline",
            fontproperties=english_font, fontsize=PANEL_FONT_SIZE, fontweight="normal",
        )

    tissue_handles = [
        patches.Patch(facecolor=color, edgecolor="black", linewidth=0.3, label=label)
        for label, color in zip(ROW_LABELS[2:], TISSUE_COLORS)
    ]
    figure.legend(
        handles=tissue_handles, loc="lower center", bbox_to_anchor=(0.5, 0.044),
        ncol=7, prop=chinese_font, frameon=False, handlelength=0.8, columnspacing=0.9,
    )
    error_handles = [
        patches.Patch(facecolor=color, edgecolor="black", linewidth=0.4, label=label)
        for label, color in [
            ("正确分割", "#c9c9c9"), ("过分割", "#ffffff"), ("漏分割", "#666666"),
        ]
    ]
    figure.legend(
        handles=error_handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=3, prop=chinese_font, frameon=False, handlelength=0.9, columnspacing=2,
    )
    return figure


def main():
    args = parse_args()
    tiles = load_tiles(args.assets)
    chinese_font = load_font(args.font_dir, "simsun.ttc", "SimSun", size=LABEL_FONT_SIZE)
    english_font = load_font(args.font_dir, "times.ttf", "Times New Roman", size=LABEL_FONT_SIZE)
    bold_font = load_font(
        args.font_dir, "timesbd.ttf", "Times New Roman", weight="bold", size=LABEL_FONT_SIZE,
    )
    plt.rcParams.update({
        "font.family": [english_font.get_name(), chinese_font.get_name()],
        "font.serif": [english_font.get_name(), chinese_font.get_name()],
        "font.size": LABEL_FONT_SIZE,
        "font.weight": "normal",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    figure = draw_figure(tiles, chinese_font, english_font, bold_font)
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
