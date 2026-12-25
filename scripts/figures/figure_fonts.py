"""供项目绘图脚本共用的字体加载函数。"""

from pathlib import Path

from matplotlib import font_manager


def load_font(directory, filename, family, weight="normal", size=24):
    """优先读取项目字体，随后查找系统中同名字体。"""
    path = Path(directory) / filename
    if not path.is_file():
        requested = font_manager.FontProperties(family=family, weight=weight)
        try:
            path = Path(font_manager.findfont(requested, fallback_to_default=False))
        except ValueError as error:
            raise FileNotFoundError(
                "缺少字体，请将对应字体文件放入字体目录\n" + str(Path(directory) / filename)
            ) from error
    font_manager.fontManager.addfont(str(path))
    actual_family = font_manager.FontProperties(fname=str(path)).get_name()
    # 同时指定文件和 family，让 PNG/PDF 与 SVG 使用一致的字体名称。
    return font_manager.FontProperties(
        fname=str(path), family=[actual_family], size=size, weight=weight,
    )
