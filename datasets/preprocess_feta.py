"""nnU-Net-style offline preprocessing for the FeTA tissue dataset.

This module adapts the deterministic preprocessing behavior of nnU-Net v2 to
the BIDS-like FeTA directory layout used by this project.  It is intentionally
not a vendored copy of nnU-Net: the training framework is not required.

Reference implementation (Apache-2.0):
https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/preprocessing/preprocessors/default_preprocessor.py

The implemented order is:
    validate -> reorient -> crop to nonzero -> MRI z-score -> resample -> save

Images are interpolated with a third-order spline.  Discrete segmentation and
foreground masks always use nearest-neighbour interpolation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

from project_paths import project_relative_path, resolve_project_path
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    inv_ornt_aff,
    io_orientation,
    ornt_transform,
)
from nibabel.processing import resample_from_to, resample_to_output


FETA_LABELS = set(range(8))


@dataclass(frozen=True)
class FetaCase:
    subject_id: str
    image_path: Path
    label_path: Path
    gestational_age: Optional[float]
    pathology: Optional[str]


def _json_value(value):
    """Convert numpy/path values into JSON-compatible Python values."""
    if isinstance(value, Path):
        return project_relative_path(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _load_participants(dataset_root: Path) -> Dict[str, Dict[str, str]]:
    path = dataset_root / "participants.tsv"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return {
            row["participant_id"].strip(): row
            for row in csv.DictReader(file, delimiter="\t")
            if row.get("participant_id")
        }


def discover_feta_cases(dataset_root: Path) -> List[FetaCase]:
    """Discover the single T2w/dseg pair under every ``sub-*/anat`` folder."""
    participants = _load_participants(dataset_root)
    cases: List[FetaCase] = []
    for subject_dir in sorted(dataset_root.glob("sub-*")):
        if not subject_dir.is_dir():
            continue
        anat_dir = subject_dir / "anat"
        images = sorted(anat_dir.glob("*_T2w.nii.gz"))
        labels = sorted(anat_dir.glob("*_dseg.nii.gz"))
        if len(images) != 1 or len(labels) != 1:
            raise RuntimeError(
                f"{subject_dir.name}: expected one T2w and one dseg in {anat_dir}; "
                f"found T2w={len(images)}, dseg={len(labels)}"
            )
        row = participants.get(subject_dir.name, {})
        age_text = row.get("Gestational age", "").strip()
        cases.append(
            FetaCase(
                subject_id=subject_dir.name,
                image_path=images[0],
                label_path=labels[0],
                gestational_age=float(age_text) if age_text else None,
                pathology=row.get("Pathology") or None,
            )
        )
    if not cases:
        raise RuntimeError(f"No FeTA subjects were found below {dataset_root}")
    return cases


def _load_3d(path: Path) -> nib.Nifti1Image:
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3-D NIfTI, got {image.shape}: {path}")
    if not np.isfinite(image.affine).all():
        raise ValueError(f"Non-finite affine values: {path}")
    return image


def _reorient(image: nib.Nifti1Image, target_axcodes: str) -> nib.Nifti1Image:
    if len(target_axcodes) != 3:
        raise ValueError("orientation must contain three axis codes, for example RAS or RAI")
    source = io_orientation(image.affine)
    target = axcodes2ornt(tuple(target_axcodes.upper()))
    transform = ornt_transform(source, target)
    data = apply_orientation(np.asanyarray(image.dataobj), transform)
    affine = image.affine @ inv_ornt_aff(transform, image.shape)
    return nib.Nifti1Image(data, affine, image.header.copy())


def _same_grid(left: nib.Nifti1Image, right: nib.Nifti1Image) -> bool:
    return left.shape == right.shape and np.allclose(left.affine, right.affine, atol=1e-4)


def _foreground_mask(data: np.ndarray) -> np.ndarray:
    finite = np.isfinite(data)
    if not finite.all():
        raise ValueError("MRI contains NaN or infinite values")
    mask = finite & (np.abs(data) > 1e-8)
    if not mask.any():
        raise ValueError("MRI has no nonzero foreground voxels")
    return mask


def _bounding_box(mask: np.ndarray, margin_voxels: Sequence[int]) -> Tuple[slice, slice, slice]:
    coordinates = np.where(mask)
    slices = []
    for axis in range(3):
        start = max(0, int(coordinates[axis].min()) - int(margin_voxels[axis]))
        stop = min(mask.shape[axis], int(coordinates[axis].max()) + 1 + int(margin_voxels[axis]))
        slices.append(slice(start, stop))
    return tuple(slices)  # type: ignore[return-value]


def _crop_affine(affine: np.ndarray, crop: Sequence[slice]) -> np.ndarray:
    offset = np.array([crop[0].start, crop[1].start, crop[2].start, 1.0], dtype=np.float64)
    result = affine.copy()
    result[:3, 3] = (affine @ offset)[:3]
    return result


def _crop_image(image: nib.Nifti1Image, crop: Sequence[slice], dtype) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj)[tuple(crop)].astype(dtype, copy=False)
    return nib.Nifti1Image(data, _crop_affine(image.affine, crop), image.header.copy())


def _zscore_foreground(data: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, float, float]:
    foreground = data[mask].astype(np.float64, copy=False)
    mean = float(foreground.mean())
    std = float(foreground.std())
    if not math.isfinite(std) or std < 1e-8:
        raise ValueError(f"Foreground standard deviation is invalid: {std}")
    normalized = np.zeros(data.shape, dtype=np.float32)
    normalized[mask] = ((data[mask] - mean) / std).astype(np.float32)
    return normalized, mean, std


def _safe_output_path(output_root: Path, relative_path: Path) -> Path:
    output = (output_root / relative_path).resolve()
    root = output_root.resolve()
    if os.path.commonpath([str(root), str(output)]) != str(root):
        raise ValueError(f"Output escaped the requested output root: {output}")
    return output


def _save_nifti(image: nib.Nifti1Image, path: Path, dtype, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite to replace it): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.set_data_dtype(dtype)
    nib.save(image, str(path))


def preprocess_pair(
    image_path: Path,
    label_path: Path,
    output_image_path: Path,
    output_label_path: Path,
    metadata_path: Path,
    orientation: str,
    target_spacing: Sequence[float],
    crop_margin_mm: float,
    overwrite: bool,
    repair_label_grid: bool,
    expected_labels: Optional[set] = FETA_LABELS,
    label_value_map: Optional[Dict[int, int]] = None,
) -> Dict:
    """Preprocess one image/label pair and return its restoration properties."""
    source_image = _load_3d(image_path)
    source_label = _load_3d(label_path)
    source_properties = {
        "image_shape": list(source_image.shape),
        "image_affine": source_image.affine.tolist(),
        "image_spacing": list(source_image.header.get_zooms()[:3]),
        "image_orientation": list(nib.aff2axcodes(source_image.affine)),
        "label_shape": list(source_label.shape),
        "label_affine": source_label.affine.tolist(),
        "label_orientation": list(nib.aff2axcodes(source_label.affine)),
    }

    image = _reorient(source_image, orientation)
    label = _reorient(source_label, orientation)
    if not _same_grid(image, label):
        if not repair_label_grid:
            raise ValueError(
                "T2w/dseg grids differ after orientation normalization. Inspect the case or rerun "
                "with --repair-label-grid to resample dseg onto the T2w grid. "
                f"image={image_path}, label={label_path}"
            )
        label = resample_from_to(label, image, order=0, mode="constant", cval=0)

    image_data = np.asarray(image.dataobj, dtype=np.float32)
    label_data = np.rint(np.asarray(label.dataobj)).astype(np.int16)
    source_labels = set(int(value) for value in np.unique(label_data))
    if label_value_map is not None:
        unknown = source_labels - set(label_value_map)
        if unknown:
            raise ValueError(
                f"Unexpected source labels {sorted(unknown)} in {label_path}; "
                f"configured mapping accepts {sorted(label_value_map)}"
            )
        mapped = np.zeros_like(label_data, dtype=np.int16)
        for source_value, target_value in label_value_map.items():
            mapped[label_data == int(source_value)] = int(target_value)
        label_data = mapped
    unique_before = set(int(value) for value in np.unique(label_data))
    if expected_labels is not None and not unique_before.issubset(expected_labels):
        raise ValueError(f"Unexpected labels {sorted(unique_before)} in {label_path}")

    foreground = _foreground_mask(image_data)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    margin_voxels = np.ceil(float(crop_margin_mm) / spacing).astype(int)
    crop = _bounding_box(foreground, margin_voxels)
    cropped_affine = _crop_affine(image.affine, crop)
    cropped_image_data = image_data[crop]
    cropped_label_data = label_data[crop]
    cropped_foreground = foreground[crop]

    normalized, mean, std = _zscore_foreground(cropped_image_data, cropped_foreground)
    normalized_image = nib.Nifti1Image(normalized, cropped_affine, image.header.copy())
    cropped_label = nib.Nifti1Image(cropped_label_data, cropped_affine, label.header.copy())
    cropped_mask = nib.Nifti1Image(cropped_foreground.astype(np.uint8), cropped_affine)

    spacing_tuple = tuple(float(value) for value in target_spacing)
    resampled_image = resample_to_output(
        normalized_image,
        voxel_sizes=spacing_tuple,
        order=3,
        mode="constant",
        cval=0.0,
    )
    target_grid = (resampled_image.shape, resampled_image.affine)
    resampled_label = resample_from_to(cropped_label, target_grid, order=0, mode="constant", cval=0)
    resampled_mask = resample_from_to(cropped_mask, target_grid, order=0, mode="constant", cval=0)

    final_mask = np.asarray(resampled_mask.dataobj) > 0.5
    final_image_data = np.asarray(resampled_image.dataobj, dtype=np.float32)
    final_image_data[~final_mask] = 0.0
    final_label_data = np.rint(np.asarray(resampled_label.dataobj)).astype(np.uint8)
    final_label_data[~final_mask] = 0
    unique_after = set(int(value) for value in np.unique(final_label_data))
    if expected_labels is not None and not unique_after.issubset(expected_labels):
        raise RuntimeError(f"Interpolation created invalid labels: {sorted(unique_after)}")

    final_image = nib.Nifti1Image(final_image_data, resampled_image.affine, resampled_image.header.copy())
    final_label = nib.Nifti1Image(final_label_data, resampled_image.affine, resampled_label.header.copy())
    _save_nifti(final_image, output_image_path, np.float32, overwrite)
    _save_nifti(final_label, output_label_path, np.uint8, overwrite)

    properties = {
        "method": "nnU-Net-style FeTA offline preprocessing",
        "source_image": project_relative_path(image_path),
        "source_label": project_relative_path(label_path),
        "source": source_properties,
        "orientation": orientation.upper(),
        "target_spacing": list(spacing_tuple),
        "crop_bbox_after_reorientation": [
            [int(axis_slice.start), int(axis_slice.stop)] for axis_slice in crop
        ],
        "crop_margin_mm": float(crop_margin_mm),
        "shape_after_crop_before_resampling": list(normalized.shape),
        "preprocessed_shape": list(final_image.shape),
        "preprocessed_affine": final_image.affine.tolist(),
        "foreground_mean_before_normalization": mean,
        "foreground_std_before_normalization": std,
        "source_labels": sorted(source_labels),
        "label_value_map": (
            {str(key): int(value) for key, value in label_value_map.items()}
            if label_value_map is not None
            else None
        ),
        "labels_before": sorted(unique_before),
        "labels_after": sorted(unique_after),
        "restoration": {
            "target_shape": list(source_image.shape),
            "target_affine": source_image.affine.tolist(),
            "prediction_interpolation_order": 0,
        },
    }
    if metadata_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {metadata_path}")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(properties, file, indent=2, ensure_ascii=False, default=_json_value)
    return properties


def _write_lines(path: Path, values: Sequence[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists (use --overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for value in values:
            file.write(f"{value}\n")


def preprocess_feta_dataset(args: argparse.Namespace) -> None:
    input_root = resolve_project_path(args.input_root)
    output_root = resolve_project_path(args.output_root)
    assert input_root is not None and output_root is not None
    if input_root == output_root:
        raise ValueError("Input and output roots must differ; raw FeTA data will never be overwritten")
    cases = discover_feta_cases(input_root)
    if args.subjects:
        requested = set(args.subjects)
        cases = [case for case in cases if case.subject_id in requested]
        found = {case.subject_id for case in cases}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested subjects were not found: {', '.join(missing)}")
    print(f"[FeTA preprocessing] discovered {len(cases)} cases")

    image_list: List[str] = []
    label_list: List[str] = []
    age_list: List[str] = []
    summary_cases: List[Dict] = []
    for index, case in enumerate(cases, start=1):
        output_anat = _safe_output_path(output_root, Path(case.subject_id) / "anat")
        image_name = case.image_path.name.replace("_T2w.nii.gz", "_desc-preproc_T2w.nii.gz")
        label_name = case.label_path.name.replace("_dseg.nii.gz", "_desc-preproc_dseg.nii.gz")
        output_image = output_anat / image_name
        output_label = output_anat / label_name
        metadata = output_anat / f"{case.subject_id}_desc-preproc_properties.json"
        print(f"[{index:03d}/{len(cases):03d}] {case.subject_id}")
        properties = preprocess_pair(
            case.image_path,
            case.label_path,
            output_image,
            output_label,
            metadata,
            orientation=args.orientation,
            target_spacing=args.spacing,
            crop_margin_mm=args.crop_margin_mm,
            overwrite=args.overwrite,
            repair_label_grid=args.repair_label_grid,
        )
        properties.update(
            {
                "subject_id": case.subject_id,
                "gestational_age": case.gestational_age,
                "pathology": case.pathology,
                "output_image": project_relative_path(output_image),
                "output_label": project_relative_path(output_label),
            }
        )
        with metadata.open("w", encoding="utf-8") as file:
            json.dump(properties, file, indent=2, ensure_ascii=False, default=_json_value)
        image_list.append(project_relative_path(output_image))
        label_list.append(project_relative_path(output_label))
        age_list.append(str(case.gestational_age if case.gestational_age is not None else args.default_age))
        summary_cases.append(properties)

    manifests = output_root / "manifests"
    _write_lines(manifests / "mri_list.txt", image_list, args.overwrite)
    _write_lines(manifests / "mask_list.txt", label_list, args.overwrite)
    _write_lines(manifests / "gestational_age.txt", age_list, args.overwrite)
    summary_path = output_root / "preprocessing_summary.json"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(f"Summary already exists (use --overwrite): {summary_path}")
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "input_root": project_relative_path(input_root),
                "output_root": project_relative_path(output_root),
                "number_of_cases": len(cases),
                "orientation": args.orientation.upper(),
                "target_spacing": list(args.spacing),
                "crop_margin_mm": args.crop_margin_mm,
                "cases": summary_cases,
            },
            file,
            indent=2,
            ensure_ascii=False,
            default=_json_value,
        )
    print(f"[FeTA preprocessing] complete: {output_root}")
    print(f"[FeTA preprocessing] training lists: {manifests}")


def preprocess_crl_atlases(args: argparse.Namespace) -> None:
    """Apply the same deterministic spatial/intensity pipeline to CRL 21--38."""
    if not args.atlas_input_root and not args.atlas_output_root:
        return
    if not args.atlas_input_root or not args.atlas_output_root:
        raise ValueError("--atlas-input-root and --atlas-output-root must be provided together")
    input_root = resolve_project_path(args.atlas_input_root)
    output_root = resolve_project_path(args.atlas_output_root)
    assert input_root is not None and output_root is not None
    if input_root == output_root:
        raise ValueError("Atlas input and output roots must differ")

    entries = []
    for age in range(21, 39):
        stem = f"STA{age}exp" if age >= 36 else f"STA{age}"
        image_path = input_root / f"{stem}.nii.gz"
        label_path = input_root / f"{stem}_tissue.nii.gz"
        if not image_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(f"CRL atlas pair is incomplete for week {age}: {image_path}, {label_path}")
        output_image = _safe_output_path(output_root, Path(image_path.name))
        output_label = _safe_output_path(output_root, Path(label_path.name))
        metadata = _safe_output_path(output_root, Path(f"{stem}_properties.json"))
        print(f"[CRL atlas preprocessing] week {age}")
        properties = preprocess_pair(
            image_path,
            label_path,
            output_image,
            output_label,
            metadata,
            orientation=args.orientation,
            target_spacing=args.spacing,
            crop_margin_mm=args.crop_margin_mm,
            overwrite=args.overwrite,
            repair_label_grid=args.repair_label_grid,
            expected_labels=None,
        )
        properties["gestational_age"] = age
        with metadata.open("w", encoding="utf-8") as file:
            json.dump(properties, file, indent=2, ensure_ascii=False, default=_json_value)
        entries.append(properties)

    summary = output_root / "preprocessing_summary.json"
    if summary.exists() and not args.overwrite:
        raise FileExistsError(f"Summary already exists (use --overwrite): {summary}")
    with summary.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "input_root": project_relative_path(input_root),
                "output_root": project_relative_path(output_root),
                "orientation": args.orientation.upper(),
                "target_spacing": list(args.spacing),
                "atlases": entries,
            },
            file,
            indent=2,
            ensure_ascii=False,
            default=_json_value,
        )
    print(f"[CRL atlas preprocessing] complete: {output_root}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="nnU-Net-style deterministic offline preprocessing for FeTA T2w tissue segmentation"
    )
    parser.add_argument("--config", help="Optional preprocessing JSON; command-line values override JSON values")
    parser.add_argument("--input-root", help="FeTA root containing participants.tsv and sub-*")
    parser.add_argument("--output-root", help="Separate directory for preprocessed outputs")
    parser.add_argument(
        "--orientation",
        default=None,
        choices=("RAS", "RAI"),
        help="Common anatomical orientation. RAS is the project default; Peng et al. used RAI.",
    )
    parser.add_argument(
        "--spacing",
        nargs=3,
        type=float,
        default=None,
        metavar=("SX", "SY", "SZ"),
        help="Target voxel spacing in millimetres",
    )
    parser.add_argument(
        "--crop-margin-mm",
        type=float,
        default=None,
        help="Physical margin around the nonzero crop; 0 reproduces nnU-Net-style tight cropping",
    )
    parser.add_argument("--default-age", type=float, default=None)
    parser.add_argument(
        "--subjects",
        nargs="+",
        help="Optional subject IDs for a QC/smoke run, for example sub-001 sub-041",
    )
    parser.add_argument(
        "--repair-label-grid",
        action="store_true",
        default=None,
        help="Nearest-neighbour resample a mismatched dseg onto its T2w grid instead of failing integrity checks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Replace existing files inside output-root",
    )
    parser.add_argument("--atlas-input-root", help="Optional raw CRL 2017v3 atlas directory")
    parser.add_argument("--atlas-output-root", help="Separate output directory for preprocessed CRL atlases")
    return parser


def _merge_json_config(args: argparse.Namespace) -> argparse.Namespace:
    if args.config:
        config_path = resolve_project_path(args.config)
        assert config_path is not None
        if not config_path.is_file():
            raise FileNotFoundError(f"Preprocessing config not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)
        supported = {
            "input_root",
            "output_root",
            "atlas_input_root",
            "atlas_output_root",
            "orientation",
            "spacing",
            "crop_margin_mm",
            "default_age",
            "repair_label_grid",
            "overwrite",
            "subjects",
        }
        unknown = sorted(key for key in config if not key.startswith("_") and key not in supported)
        if unknown:
            raise ValueError(f"Unknown preprocessing config keys: {', '.join(unknown)}")
        for key in supported:
            if getattr(args, key, None) is None and key in config:
                setattr(args, key, config[key])

    defaults = {
        "orientation": "RAS",
        "spacing": [0.5, 0.5, 0.5],
        "crop_margin_mm": 0.0,
        "default_age": 28.0,
        "repair_label_grid": False,
        "overwrite": False,
        "subjects": [],
    }
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if not args.input_root or not args.output_root:
        raise ValueError(
            "input_root and output_root are required. Provide --config or both command-line arguments."
        )
    args.orientation = str(args.orientation).upper()
    if args.orientation not in {"RAS", "RAI"}:
        raise ValueError("orientation must be RAS or RAI")
    if not isinstance(args.spacing, (list, tuple)) or len(args.spacing) != 3:
        raise ValueError("spacing must contain exactly three values")
    args.spacing = [float(value) for value in args.spacing]
    return args


def main() -> None:
    args = _merge_json_config(build_parser().parse_args())
    if any(value <= 0 for value in args.spacing):
        raise ValueError("All target spacing values must be positive")
    if args.crop_margin_mm < 0:
        raise ValueError("crop-margin-mm must be non-negative")
    preprocess_feta_dataset(args)
    preprocess_crl_atlases(args)


if __name__ == "__main__":
    main()
