"""Cross-platform Matplotlib typography for experiment figures.

Latin glyphs prefer Times New Roman and Chinese glyphs prefer SimSun.  The
font-family list deliberately places the Latin face first: Matplotlib uses the
following CJK face only for glyphs that Times New Roman does not contain.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_FONT_DIR = PROJECT_ROOT / "assets" / "fonts"
FONT_SUFFIXES = {".ttf", ".ttc", ".otf", ".otc"}

LATIN_FAMILIES = (
    "Times New Roman",
    "Times New Roman PS MT",
    "Nimbus Roman",
    "Nimbus Roman No9 L",
    "Liberation Serif",
    "DejaVu Serif",
)
CHINESE_FAMILIES = (
    "SimSun",
    "NSimSun",
    "宋体",
    "Noto Serif CJK SC",
    "Source Han Serif SC",
    "Source Han Serif CN",
    "Source Han Serif",
    "AR PL UMing CN",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Zen Hei",
)

_SELECTION: Optional[Dict[str, object]] = None
_ANNOUNCED = False


def _normalise_family(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _font_files(value: str) -> Iterable[Path]:
    if not value:
        return []
    path = Path(value).expanduser()
    if path.is_file() and path.suffix.lower() in FONT_SUFFIXES:
        return [path]
    if path.is_dir():
        return sorted(
            item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in FONT_SUFFIXES
        )
    return []


def _configured_font_files() -> List[Path]:
    paths: List[Path] = []
    for variable in ("MDM_TIMES_FONT_PATH", "MDM_SIMSUN_FONT_PATH", "MDM_FONT_DIR"):
        paths.extend(_font_files(os.environ.get(variable, "")))
    paths.extend(_font_files(str(PROJECT_FONT_DIR)))
    unique: List[Path] = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _register_project_fonts(font_manager) -> Tuple[List[str], List[str]]:
    registered, rejected = [], []
    for path in _configured_font_files():
        try:
            font_manager.fontManager.addfont(str(path))
            registered.append(str(path))
        except Exception as error:  # a damaged font must not hide all other fonts
            rejected.append(f"{path}: {error}")
    return registered, rejected


def _select_named_family(font_manager, candidates: Iterable[str]) -> Optional[str]:
    available = {}
    for entry in font_manager.fontManager.ttflist:
        available.setdefault(_normalise_family(entry.name), entry.name)
    for candidate in candidates:
        match = available.get(_normalise_family(candidate))
        if match:
            return match
    return None


def _supports_glyph(font_manager, entry, codepoint: int) -> bool:
    try:
        return codepoint in font_manager.get_font(entry.fname).get_charmap()
    except Exception:
        return False


def _discover_cjk_family(font_manager) -> Optional[str]:
    """Find an unrecognised but usable CJK font instead of emitting tofu."""
    entries = list(font_manager.fontManager.ttflist)
    preferred_tokens = ("serif", "song", "sung", "ming", "mincho")
    entries.sort(
        key=lambda entry: (
            not any(token in entry.name.casefold() for token in preferred_tokens),
            entry.name.casefold(),
        )
    )
    for entry in entries:
        if _supports_glyph(font_manager, entry, ord("中")):
            return entry.name
    return None


def _build_selection(font_manager) -> Dict[str, object]:
    registered, rejected = _register_project_fonts(font_manager)
    latin = _select_named_family(font_manager, LATIN_FAMILIES) or "DejaVu Serif"
    chinese = _select_named_family(font_manager, CHINESE_FAMILIES)
    if chinese is None:
        chinese = _discover_cjk_family(font_manager)
    return {
        "latin_family": latin,
        "chinese_family": chinese,
        "times_new_roman_exact": _normalise_family(latin).startswith("timesnewroman"),
        "simsun_exact": chinese is not None
        and _normalise_family(chinese) in {_normalise_family(name) for name in CHINESE_FAMILIES[:3]},
        "registered_font_files": registered,
        "rejected_font_files": rejected,
        "project_font_directory": str(PROJECT_FONT_DIR),
    }


def configure_matplotlib_fonts(require_chinese: bool = False) -> Dict[str, object]:
    """Apply consistent journal-style fonts and return the resolved families.

    Set ``require_chinese=True`` for any figure containing Chinese.  In that
    mode the function fails before plotting if no CJK font is available, which
    is safer than silently saving figures with missing glyphs.
    """
    global _ANNOUNCED, _SELECTION

    import matplotlib
    from matplotlib import font_manager

    if _SELECTION is None:
        _SELECTION = _build_selection(font_manager)
    selection = dict(_SELECTION)
    chinese = selection.get("chinese_family")
    if require_chinese and not chinese:
        raise RuntimeError(
            "No Chinese font is available, so the report would contain missing glyphs. "
            f"Place SimSun (simsun.ttc) or Source Han Serif/Noto Serif CJK in "
            f"{PROJECT_FONT_DIR}, or set MDM_SIMSUN_FONT_PATH to the font file."
        )

    families = [str(selection["latin_family"])]
    if chinese:
        families.append(str(chinese))
    # DejaVu Serif ships with Matplotlib, so it is a safe final fallback on
    # every supported platform. Do not list optional families that are absent:
    # Matplotlib would emit one ``findfont`` line for nearly every text item.
    for fallback in ("DejaVu Serif",):
        if fallback not in families:
            families.append(fallback)

    matplotlib.rcParams.update(
        {
            "font.family": families,
            "font.serif": families,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13,
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    if not _ANNOUNCED:
        print(
            "[Plot fonts] "
            f"Latin={selection['latin_family']} | "
            f"Chinese={chinese or 'unavailable'}"
        )
        if not selection["times_new_roman_exact"]:
            warnings.warn(
                "Times New Roman is unavailable; using the metrically similar serif fallback "
                f"'{selection['latin_family']}'. Add times*.ttf to assets/fonts for the exact face.",
                UserWarning,
            )
        if chinese and not selection["simsun_exact"]:
            warnings.warn(
                "SimSun is unavailable; using the CJK fallback "
                f"'{chinese}'. Add simsun.ttc to assets/fonts for exact Song typeface.",
                UserWarning,
            )
        _ANNOUNCED = True
    return selection


def matplotlib_font_report(require_chinese: bool = False) -> Dict[str, object]:
    """Return JSON-serialisable font diagnostics for report manifests."""
    return configure_matplotlib_fonts(require_chinese=require_chinese)
