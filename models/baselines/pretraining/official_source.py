"""Helpers for loading the vendored official baseline source trees.

The repositories stay unmodified at the project root. Adapters import their
published source files directly, validate the expected license file, and keep
the resolved source path/hash in the model provenance.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict

from project_paths import resolve_project_path


_MODULE_CACHE: Dict[str, ModuleType] = {}


def resolve_official_repository(repository: str, expected_file: str) -> Path:
    root = resolve_project_path(repository)
    if root is None or not root.is_dir():
        raise FileNotFoundError(
            f"Official repository was not found: {repository}. "
            "Place it under the project root or set its project-relative path in JSON."
        )
    source = root / expected_file
    license_path = root / "LICENSE"
    if not source.is_file():
        raise FileNotFoundError(f"Expected official source file was not found: {source}")
    if not license_path.is_file():
        raise FileNotFoundError(f"Official repository LICENSE was not found: {license_path}")
    return root


def load_source_module(repository: str, relative_file: str, module_tag: str) -> ModuleType:
    root = resolve_official_repository(repository, relative_file)
    source = (root / relative_file).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    module_name = f"mdm_official_{module_tag}_{digest[:12]}"
    if module_name in _MODULE_CACHE:
        return _MODULE_CACHE[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(source))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load official source module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[module_name] = module
    return module


def source_provenance(repository: str, relative_file: str) -> Dict[str, str]:
    root = resolve_official_repository(repository, relative_file)
    source = (root / relative_file).resolve()
    return {
        "repository": str(root),
        "source_file": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "license_file": str((root / "LICENSE").resolve()),
    }
