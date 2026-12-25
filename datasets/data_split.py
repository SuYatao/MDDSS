"""Persistent, subject-level holdout and cross-validation splitting.

The public entry point always returns three disjoint partitions because both
training programs need a training, validation, and internal-test set. The
configured ``mode`` determines how those partitions are constructed:

``ratio``
    One fixed split with user-defined train/validation/test ratios.
``kfold``
    One fold is the internal test set, the next fold is the validation set,
    and all remaining folds form the training set.
``leave_one_out``
    One subject is the internal test set; a configurable holdout from the
    remaining subjects is used for validation.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from project_paths import resolve_project_path, stable_path_id


SPLIT_NAMES = ("train", "val", "test")
MODE_ALIASES = {
    "ratio": "ratio",
    "holdout": "ratio",
    "fixed": "ratio",
    "kfold": "kfold",
    "k_fold": "kfold",
    "leave_one_out": "leave_one_out",
    "leave-one-out": "leave_one_out",
    "loo": "leave_one_out",
}


def _fingerprint(paths: Sequence[str]) -> str:
    canonical = "\n".join(sorted(stable_path_id(path) for path in paths))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _subject_id(path: str, subject_regex: str) -> str:
    match = re.search(subject_regex, path, flags=re.IGNORECASE)
    if match:
        return match.group(1) if match.lastindex else match.group(0)

    name = Path(path).name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    return Path(name).stem


def _normalise_mode(value: object) -> str:
    raw = str(value or "ratio").strip().lower()
    if raw not in MODE_ALIASES:
        choices = ", ".join(sorted({"ratio", "kfold", "leave_one_out"}))
        raise ValueError(f"data.split.mode must be one of: {choices}; got {value!r}")
    return MODE_ALIASES[raw]


def _split_counts(num_subjects: int, ratios: Sequence[float]) -> List[int]:
    if num_subjects < 3:
        raise ValueError("A 3-way train/val/test split requires at least 3 subjects")
    if len(ratios) != 3 or any(float(value) <= 0 for value in ratios):
        raise ValueError("data.split.ratios must contain three positive values")

    total = sum(float(value) for value in ratios)
    normalised = [float(value) / total for value in ratios]
    raw = [num_subjects * value for value in normalised]
    counts = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda i: raw[i] - counts[i], reverse=True):
        if sum(counts) == num_subjects:
            break
        counts[index] += 1

    # Preserve all three partitions for small datasets.
    for empty_index, count in enumerate(counts):
        if count == 0:
            donor = max(range(3), key=lambda i: counts[i])
            counts[donor] -= 1
            counts[empty_index] += 1
    return counts


def _group_subjects(paths: Sequence[str], subject_regex: str):
    groups = defaultdict(list)
    # ``paths`` have already been converted to portable identifiers by the
    # caller; avoiding another filesystem resolution matters across many folds.
    for path in paths:
        groups[_subject_id(path, subject_regex)].append(path)
    return groups


def _ratio_subject_splits(subjects: List[str], split_cfg: Dict) -> Dict[str, List[str]]:
    ratios = [float(value) for value in split_cfg.get("ratios", [0.6, 0.2, 0.2])]
    train_count, val_count, test_count = _split_counts(len(subjects), ratios)
    return {
        "train": subjects[:train_count],
        "val": subjects[train_count:train_count + val_count],
        "test": subjects[train_count + val_count:train_count + val_count + test_count],
    }


def _kfold_subject_splits(subjects: List[str], split_cfg: Dict):
    cfg = split_cfg.get("kfold", {})
    if not isinstance(cfg, dict):
        raise ValueError("data.split.kfold must be an object")
    n_splits = int(cfg.get("n_splits", 5))
    fold = int(cfg.get("fold", 1))
    validation_fold_offset = int(cfg.get("validation_fold_offset", 1))
    if n_splits < 3:
        raise ValueError("K-fold mode requires data.split.kfold.n_splits >= 3")
    if n_splits > len(subjects):
        raise ValueError(
            f"K-fold n_splits={n_splits} exceeds the {len(subjects)} available subjects"
        )
    if not 1 <= fold <= n_splits:
        raise ValueError(f"data.split.kfold.fold must be in [1, {n_splits}]")
    if not 1 <= validation_fold_offset < n_splits:
        raise ValueError(
            "data.split.kfold.validation_fold_offset must be between 1 and n_splits-1"
        )

    folds = [subjects[index::n_splits] for index in range(n_splits)]
    test_index = fold - 1
    val_index = (test_index + validation_fold_offset) % n_splits
    subject_splits = {
        "train": [
            subject
            for index, items in enumerate(folds)
            if index not in {test_index, val_index}
            for subject in items
        ],
        "val": list(folds[val_index]),
        "test": list(folds[test_index]),
    }
    metadata = {
        "n_splits": n_splits,
        "fold": fold,
        "validation_fold": val_index + 1,
        "validation_fold_offset": validation_fold_offset,
    }
    return subject_splits, metadata


def _loo_subject_splits(subjects: List[str], split_cfg: Dict):
    cfg = split_cfg.get("leave_one_out", {})
    if not isinstance(cfg, dict):
        raise ValueError("data.split.leave_one_out must be an object")
    fold = int(cfg.get("fold", 1))
    if not 1 <= fold <= len(subjects):
        raise ValueError(f"data.split.leave_one_out.fold must be in [1, {len(subjects)}]")

    validation_ratio = float(cfg.get("validation_ratio", 0.2))
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError(
            "data.split.leave_one_out.validation_ratio must be greater than 0 and less than 1"
        )

    test_index = fold - 1
    test_subject = subjects[test_index]
    # Cycle from the subject after the test subject so every LOO fold is
    # deterministic and the held-out test subject can never enter validation.
    remaining = subjects[test_index + 1:] + subjects[:test_index]
    val_count = max(1, min(len(remaining) - 1, round(len(remaining) * validation_ratio)))
    subject_splits = {
        "train": remaining[val_count:],
        "val": remaining[:val_count],
        "test": [test_subject],
    }
    metadata = {
        "fold": fold,
        "num_folds": len(subjects),
        "validation_ratio": validation_ratio,
        "validation_count": val_count,
    }
    return subject_splits, metadata


def _create_payload(paths: Sequence[str], split_cfg: Dict) -> Dict:
    seed = int(split_cfg.get("seed", 42))
    mode = _normalise_mode(split_cfg.get("mode", "ratio"))
    subject_regex = split_cfg.get("subject_regex", r"sub-([^_\\/]+)")
    portable_paths = [stable_path_id(path) for path in paths]
    groups = _group_subjects(portable_paths, subject_regex)
    subjects = sorted(groups)
    random.Random(seed).shuffle(subjects)

    mode_metadata: Dict = {}
    if mode == "ratio":
        subject_splits = _ratio_subject_splits(subjects, split_cfg)
        ratio_values = [
            float(value) for value in split_cfg.get("ratios", [0.6, 0.2, 0.2])
        ]
        ratio_total = sum(ratio_values)
        # Store normalized values so [6,2,2], [60,20,20], and
        # [0.6,0.2,0.2] can safely reuse the same persisted split.
        mode_metadata["ratios"] = [value / ratio_total for value in ratio_values]
    elif mode == "kfold":
        subject_splits, mode_metadata = _kfold_subject_splits(subjects, split_cfg)
    else:
        subject_splits, mode_metadata = _loo_subject_splits(subjects, split_cfg)

    file_splits = {
        name: [path for subject in subject_splits[name] for path in groups[subject]]
        for name in SPLIT_NAMES
    }
    payload = {
        "version": 2,
        "mode": mode,
        "seed": seed,
        "subject_regex": subject_regex,
        "source_fingerprint": hashlib.sha256(
            "\n".join(sorted(portable_paths)).encode("utf-8")
        ).hexdigest(),
        "path_format": "project_relative_posix",
        "num_subjects": len(subjects),
        "subject_counts": {name: len(subject_splits[name]) for name in SPLIT_NAMES},
        "file_counts": {name: len(file_splits[name]) for name in SPLIT_NAMES},
        "subjects": subject_splits,
        "files": file_splits,
    }
    payload.update(mode_metadata)
    return payload


def _split_path(split_cfg: Dict, expected: Dict) -> Path:
    mode = expected["mode"]
    if mode == "ratio":
        raw_path = split_cfg.get("path", "data/dataset_split_60_20_20.json")
    else:
        mode_cfg = split_cfg.get(mode, {})
        raw_path = mode_cfg.get("path") if isinstance(mode_cfg, dict) else None
        if not raw_path and mode == "kfold":
            raw_path = "data/splits/feta_kfold_k{n_splits}_fold{fold}.json"
        if not raw_path:
            raw_path = "data/splits/feta_leave_one_out_fold{fold}.json"
    try:
        raw_path = str(raw_path).format(**expected)
    except KeyError as error:
        raise ValueError(f"Unknown placeholder in data split path: {error}") from error
    resolved = resolve_project_path(raw_path)
    assert resolved is not None
    return resolved


def _settings_match(payload: Dict, expected: Dict) -> bool:
    # Version-1 files predate the explicit mode key and are ratio splits.
    payload_mode = _normalise_mode(payload.get("mode", "ratio"))
    common = (
        payload_mode == expected["mode"]
        and payload.get("seed") == expected.get("seed")
        and payload.get("subject_regex") == expected.get("subject_regex")
        and payload.get("source_fingerprint") == expected.get("source_fingerprint")
    )
    if not common:
        return False
    if expected["mode"] == "ratio":
        return payload.get("ratios") == expected.get("ratios")
    if expected["mode"] == "kfold":
        keys = ("n_splits", "fold", "validation_fold", "validation_fold_offset")
        return all(payload.get(key) == expected.get(key) for key in keys)
    keys = ("fold", "num_folds", "validation_ratio", "validation_count")
    return all(payload.get(key) == expected.get(key) for key in keys)


def get_data_split_indices(paths: Sequence[str], split_cfg: Dict) -> Dict[str, List[int]]:
    """Return stable indices and persist the selected subject-level split."""
    if not paths:
        raise ValueError("Cannot split an empty dataset")
    canonical_paths = [stable_path_id(path) for path in paths]
    if len(canonical_paths) != len(set(canonical_paths)):
        raise ValueError("The MRI manifest contains duplicate file paths")

    expected = _create_payload(paths, split_cfg)
    split_path = _split_path(split_cfg, expected)
    regenerate = bool(split_cfg.get("regenerate", False))
    if split_path.is_file() and not regenerate:
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        if not _settings_match(payload, expected):
            raise RuntimeError(
                f"Existing split is stale or uses different settings: {split_path}. "
                "Choose another split path or set data.split.regenerate=true once to replace it."
            )
    else:
        payload = expected
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    index_by_path = {path: index for index, path in enumerate(canonical_paths)}
    indices = {}
    seen = set()
    for name in SPLIT_NAMES:
        split_indices = []
        for path in payload["files"][name]:
            canonical = stable_path_id(path)
            if canonical not in index_by_path:
                raise RuntimeError(f"Split contains a file not present in the dataset: {path}")
            if canonical in seen:
                raise RuntimeError(f"Data leakage: file appears in multiple splits: {path}")
            seen.add(canonical)
            split_indices.append(index_by_path[canonical])
        indices[name] = split_indices

    if len(seen) != len(paths):
        raise RuntimeError("Split does not cover every dataset file exactly once")

    counts = payload["file_counts"]
    fold_text = ""
    if payload.get("mode") == "kfold":
        fold_text = f" fold={payload['fold']}/{payload['n_splits']}"
    elif payload.get("mode") == "leave_one_out":
        fold_text = f" fold={payload['fold']}/{payload['num_folds']}"
    print(
        f"[Data split] mode={payload.get('mode', 'ratio')}{fold_text} "
        f"train={counts['train']} val={counts['val']} test={counts['test']} "
        f"subjects={payload['num_subjects']} seed={payload['seed']} path={split_path}"
    )
    return indices
