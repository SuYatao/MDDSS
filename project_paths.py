"""Cross-platform project-root path handling.

Runtime configuration and manifest paths are interpreted relative to the
repository root, never relative to the caller's current working directory.
Forward-slash project-relative paths therefore work unchanged on Windows and
Linux.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, List, Optional, Union


PROJECT_ROOT = Path(__file__).resolve().parent
PathLike = Union[str, os.PathLike]
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def is_windows_absolute(value: str) -> bool:
    return bool(_WINDOWS_ABSOLUTE.match(str(value).strip()))


def resolve_project_path(value: Optional[PathLike], *, root: Path = PROJECT_ROOT) -> Optional[Path]:
    """Resolve a path against the repository root on every operating system."""
    if value is None or not str(value).strip():
        return None
    raw = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if is_windows_absolute(raw) and os.name != "nt":
        raise ValueError(
            f"Windows absolute path cannot be used on this server: {raw}. "
            "Use a project-relative path with forward slashes."
        )
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def project_relative_path(value: PathLike, *, root: Path = PROJECT_ROOT) -> str:
    """Return a portable POSIX-style path when the target is inside the project."""
    resolved = resolve_project_path(value, root=root)
    assert resolved is not None
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def stable_path_id(value: PathLike, *, root: Path = PROJECT_ROOT) -> str:
    """Host-independent identifier used by persistent train/val/test splits."""
    portable = project_relative_path(value, root=root)
    return portable.replace("\\", "/")


def read_manifest_paths(manifest_path: PathLike, *, root: Path = PROJECT_ROOT) -> List[str]:
    """Read a project-relative manifest and return resolved runtime file paths."""
    manifest = resolve_project_path(manifest_path, root=root)
    assert manifest is not None
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    values = [line.strip() for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return [str(resolve_project_path(value, root=root)) for value in values]


def write_portable_manifest(path: PathLike, values: Iterable[PathLike], *, root: Path = PROJECT_ROOT) -> Path:
    manifest = resolve_project_path(path, root=root)
    assert manifest is not None
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = [project_relative_path(value, root=root) for value in values]
    manifest.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return manifest
