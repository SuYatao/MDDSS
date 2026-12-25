"""One-time migration of runtime manifests and split files to portable paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

from datasets.data_split import _fingerprint
from project_paths import PROJECT_ROOT, project_relative_path, resolve_project_path


DEFAULT_MANIFESTS = (
    "data/feta_2.4_preprocessed/manifests/mri_list.txt",
    "data/feta_2.4_preprocessed/manifests/mask_list.txt",
)


def _portable_legacy_path(value: str) -> str:
    """Convert current-host or historical Windows project paths."""
    value = value.strip()
    try:
        return project_relative_path(value)
    except (ValueError, OSError):
        normalized = value.replace("\\", "/")
        marker = f"/{PROJECT_ROOT.name}/"
        position = normalized.lower().find(marker.lower())
        if position < 0:
            raise ValueError(f"Path is outside the project and cannot be made portable: {value}")
        return normalized[position + len(marker):]


def migrate_manifest(path: str, verify_files: bool = True) -> List[str]:
    manifest = resolve_project_path(path)
    assert manifest is not None
    if not manifest.is_file():
        return []
    values = [line.strip() for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    portable = [_portable_legacy_path(value) for value in values]
    if len(portable) != len(set(portable)):
        raise RuntimeError(f"Portable manifest would contain duplicates: {manifest}")
    if verify_files:
        missing = [value for value in portable if not resolve_project_path(value).is_file()]
        if missing:
            raise FileNotFoundError(f"Portable manifest target does not exist: {missing[0]}")
    manifest.write_text("".join(f"{value}\n" for value in portable), encoding="utf-8")
    print(f"[Portable paths] {manifest.relative_to(PROJECT_ROOT)}: {len(portable)} entries")
    return portable


def migrate_split(path: str) -> None:
    split_path = resolve_project_path(path)
    assert split_path is not None
    if not split_path.is_file():
        return
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    all_paths: List[str] = []
    for split_name in ("train", "val", "test"):
        portable = [_portable_legacy_path(value) for value in files.get(split_name, [])]
        files[split_name] = portable
        all_paths.extend(portable)
        expected = int(payload.get("file_counts", {}).get(split_name, len(portable)))
        if len(portable) != expected:
            raise RuntimeError(f"Split count changed for {split_name}: {len(portable)} vs {expected}")
    if len(all_paths) != len(set(all_paths)):
        raise RuntimeError("Portable split contains duplicate files")
    payload["source_fingerprint"] = _fingerprint(all_paths)
    payload["path_format"] = "project_relative_posix"
    split_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "[Portable paths] split preserved: "
        + " ".join(
            f"{name}={len(files.get(name, []))}" for name in ("train", "val", "test")
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate manifests/split JSON to project-relative paths")
    parser.add_argument("--manifest", action="append", default=[], help="Manifest path; repeat as needed")
    parser.add_argument("--split", required=True)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    manifests: Iterable[str] = args.manifest or DEFAULT_MANIFESTS
    for path in manifests:
        migrate_manifest(path, verify_files=not args.no_verify)
    migrate_split(args.split)


if __name__ == "__main__":
    main()
