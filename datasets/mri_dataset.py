"""
datasets/mri_dataset.py
MRI 数据集加载器

支持:
  - 从 txt 文件读取 .nii.gz 文件路径列表
  - 随机翻转、裁剪等数据增强
  - 自动调整到目标分辨率 (input_size)
  - 同时加载 atlas (模板) 用于配准损失

txt 文件格式（每行一个相对于项目根目录的路径，例如）:
    data/feta_2.4_preprocessed/sub-001/anat/sub-001_desc-preproc_T2w.nii.gz
    data/feta_2.4_preprocessed/sub-002/anat/sub-002_desc-preproc_T2w.nii.gz
    ...
"""
import os
import random
import math
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from project_paths import read_manifest_paths, resolve_project_path


# CRL 2017v3 tissue parcellations use a finer label protocol than FeTA.
# These groups create seven foreground priors in FeTA order; they are atlas
# priors only and are never used as subject-level supervision labels.
CRL_TO_FETA_LABELS = {
    1: (124,),
    2: (112, 113),
    3: (91, 110, 111, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123),
    4: (92, 93),
    5: (100, 101, 102, 103, 104, 105, 106, 107),
    6: (37, 38, 41, 42, 71, 72, 73, 74, 75, 76, 77, 78, 108, 109),
    7: (94, 95, 96, 97, 98, 99),
}


def _random_elastic_grid(
    shape: Tuple[int, int, int],
    max_displacement_voxels: float,
    control_grid_size: int,
    smooth_steps: int = 2,
) -> torch.Tensor:
    """Create one smooth normalized sampling grid for synchronized 3-D warping."""
    depth, height, width = (int(value) for value in shape)
    control = max(2, int(control_grid_size))
    displacement = torch.randn(1, 3, control, control, control)
    displacement = F.interpolate(
        displacement,
        size=(depth, height, width),
        mode="trilinear",
        align_corners=True,
    )
    for _ in range(max(0, int(smooth_steps))):
        displacement = F.avg_pool3d(displacement, kernel_size=5, stride=1, padding=2)
    displacement = displacement / displacement.abs().amax().clamp_min(1e-6)
    amplitude = float(max_displacement_voxels) * float(torch.empty(()).uniform_(0.5, 1.0))
    displacement = displacement * amplitude

    z = torch.linspace(-1.0, 1.0, depth)
    y = torch.linspace(-1.0, 1.0, height)
    x = torch.linspace(-1.0, 1.0, width)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    base = torch.stack((xx, yy, zz), dim=-1).unsqueeze(0)
    normalized = torch.stack(
        (
            displacement[:, 2] * (2.0 / max(width - 1, 1)),
            displacement[:, 1] * (2.0 / max(height - 1, 1)),
            displacement[:, 0] * (2.0 / max(depth - 1, 1)),
        ),
        dim=-1,
    )
    return base + normalized


def _warp_with_grid(
    tensor: torch.Tensor,
    grid: torch.Tensor,
    mode: str,
    padding_mode: str,
) -> torch.Tensor:
    original_dtype = tensor.dtype
    warped = F.grid_sample(
        tensor.unsqueeze(0).float(),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    ).squeeze(0)
    if not original_dtype.is_floating_point:
        return warped.round().to(original_dtype)
    return warped.to(original_dtype)


def _normalize_mri(arr: np.ndarray) -> np.ndarray:
    """将MRI强度归一化到 [0, 1]"""
    vmin = arr.min()
    vmax = arr.max()
    if vmax - vmin < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - vmin) / (vmax - vmin)).astype(np.float32)


def _resize_volume(
    arr: np.ndarray,
    target_size: int,
    mode: str = "trilinear",
) -> np.ndarray:
    """将3D体积调整到 target_size^3"""
    import torch.nn.functional as F

    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W,D)
    kwargs = {"align_corners": False} if mode in {"linear", "bilinear", "bicubic", "trilinear"} else {}
    out = F.interpolate(t, size=(target_size, target_size, target_size), mode=mode, **kwargs)
    return out.squeeze(0).squeeze(0).numpy()


def _load_nii(path: str, target_size: int, normalize: bool = True) -> np.ndarray:
    """Load a NIfTI volume and optionally apply legacy min-max normalization."""
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if normalize:
        arr = _normalize_mri(arr)
    if arr.shape != (target_size, target_size, target_size):
        arr = _resize_volume(arr, target_size)
    return arr


def _load_mask_nii(path: str, target_size: int) -> np.ndarray:
    """Load an integer multi-tissue label map with nearest interpolation."""
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.shape != (target_size, target_size, target_size):
        arr = _resize_volume(arr, target_size, mode="nearest")
    return np.rint(arr).astype(np.int64)


def _load_prob_nii(path: str, target_size: int) -> np.ndarray:
    """Load a 3-D/4-D probability atlas as ``(K, D, H, W)``."""
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    elif arr.ndim == 4:
        # Most NIfTI probability maps store class/channel on the last axis.
        target_shape = (target_size, target_size, target_size)
        if arr.shape[1:] == target_shape:
            pass
        elif arr.shape[:3] == target_shape:
            arr = np.moveaxis(arr, -1, 0)
        elif arr.shape[-1] <= 32:
            arr = np.moveaxis(arr, -1, 0)
        elif arr.shape[0] > 32:
            raise ValueError(f"Cannot infer tissue axis for probability atlas {path}: {arr.shape}")
    else:
        raise ValueError(f"Probability atlas must be 3-D or 4-D, got {arr.shape}")

    tensor = torch.from_numpy(arr).unsqueeze(0).float()
    if tensor.shape[2:] != (target_size, target_size, target_size):
        import torch.nn.functional as F

        tensor = F.interpolate(
            tensor,
            size=(target_size, target_size, target_size),
            mode="trilinear",
            align_corners=False,
        )
    return tensor.squeeze(0).clamp(0.0, 1.0).numpy().astype(np.float32)


def _crl_atlas_stem(age: int) -> str:
    return f"STA{age}exp" if age >= 36 else f"STA{age}"


class GestationalAtlasBank:
    """Lazy CRL 21--38 week atlas loader with continuous age interpolation."""

    def __init__(
        self,
        atlas_dir: str,
        input_size: int,
        min_age: int = 21,
        max_age: int = 38,
        interpolate: bool = True,
        use_tissue_prior: bool = True,
        preprocessed: bool = False,
    ):
        atlas_dir = str(resolve_project_path(atlas_dir))
        if not os.path.isdir(atlas_dir):
            raise FileNotFoundError(f"Gestational atlas directory not found: {atlas_dir}")
        self.atlas_dir = atlas_dir
        self.input_size = int(input_size)
        self.min_age = int(min_age)
        self.max_age = int(max_age)
        self.interpolate = bool(interpolate)
        self.use_tissue_prior = bool(use_tissue_prior)
        self.preprocessed = bool(preprocessed)
        self._template_cache: Dict[int, torch.Tensor] = {}
        self._label_cache: Dict[int, torch.Tensor] = {}

        missing = []
        for age in range(self.min_age, self.max_age + 1):
            stem = _crl_atlas_stem(age)
            if not os.path.isfile(os.path.join(self.atlas_dir, f"{stem}.nii.gz")):
                missing.append(f"{stem}.nii.gz")
            if self.use_tissue_prior and not os.path.isfile(
                os.path.join(self.atlas_dir, f"{stem}_tissue.nii.gz")
            ):
                missing.append(f"{stem}_tissue.nii.gz")
        if missing:
            raise FileNotFoundError(
                "CRL atlas bank is incomplete; first missing file: " + missing[0]
            )

    def _load_template(self, age: int) -> torch.Tensor:
        if age not in self._template_cache:
            path = os.path.join(self.atlas_dir, f"{_crl_atlas_stem(age)}.nii.gz")
            self._template_cache[age] = torch.from_numpy(
                _load_nii(path, self.input_size, normalize=not self.preprocessed)
            ).unsqueeze(0)
        return self._template_cache[age]

    def _load_labels(self, age: int) -> torch.Tensor:
        if age not in self._label_cache:
            path = os.path.join(self.atlas_dir, f"{_crl_atlas_stem(age)}_tissue.nii.gz")
            labels = _load_mask_nii(path, self.input_size)
            self._label_cache[age] = torch.from_numpy(labels).to(torch.uint8)
        return self._label_cache[age]

    @staticmethod
    def _labels_to_feta_prior(labels: torch.Tensor) -> torch.Tensor:
        priors = []
        for feta_label in range(1, 8):
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for crl_label in CRL_TO_FETA_LABELS[feta_label]:
                mask.logical_or_(labels == crl_label)
            priors.append(mask.float())
        return torch.stack(priors, dim=0)

    def get(self, gestational_age: float):
        age = min(max(float(gestational_age), self.min_age), self.max_age)
        if self.interpolate:
            lower_age = int(math.floor(age))
            upper_age = int(math.ceil(age))
            alpha = age - lower_age
        else:
            lower_age = int(round(age))
            upper_age = lower_age
            alpha = 0.0

        lower_template = self._load_template(lower_age)
        if upper_age == lower_age:
            template = lower_template.clone()
        else:
            upper_template = self._load_template(upper_age)
            template = torch.lerp(lower_template, upper_template, alpha)

        tissue_prior = None
        if self.use_tissue_prior:
            lower_prior = self._labels_to_feta_prior(self._load_labels(lower_age))
            if upper_age == lower_age:
                tissue_prior = lower_prior
            else:
                upper_prior = self._labels_to_feta_prior(self._load_labels(upper_age))
                tissue_prior = torch.lerp(lower_prior, upper_prior, alpha)
        return template, tissue_prior, lower_age, upper_age, float(alpha)


def _parse_age_line(line: str) -> float:
    """Parse a gestational age value from a text line."""
    tokens = line.replace(",", " ").split()
    for token in reversed(tokens):
        try:
            return float(token)
        except ValueError:
            continue
    raise ValueError(f"No numeric gestational age found in line: {line}")


class MRIDataset(Dataset):
    """
    Brain MRI 预训练数据集

    参数:
        data_list_path: txt 文件路径，每行一个 .nii.gz 文件路径
        atlas_path: atlas 模板文件路径 (.nii.gz)
        input_size: 目标图像尺寸 (立方体边长)
        augment: 是否使用训练期数据增强（同步随机翻转及可选随机弹性形变）
    """

    def __init__(
        self,
        data_list_path: str,
        atlas_path: Optional[str],
        atlas_dir: Optional[str] = None,
        atlas_min_age: int = 21,
        atlas_max_age: int = 38,
        atlas_interpolation: bool = True,
        crl_tissue_prior: bool = True,
        mask_list_path: Optional[str] = None,
        gestational_age_path: Optional[str] = None,
        default_gestational_age: Optional[float] = None,
        prob_atlas_path: Optional[str] = None,
        tissue_atlas_paths: Optional[List[str]] = None,
        input_size: int = 64,
        augment: bool = True,
        input_preprocessed: bool = False,
        atlas_preprocessed: bool = False,
        augmentation_cfg: Optional[Dict] = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.augment = augment
        self.input_preprocessed = bool(input_preprocessed)
        self.atlas_preprocessed = bool(atlas_preprocessed)
        self.augmentation_cfg = dict(augmentation_cfg or {})
        self.default_gestational_age = (
            float(default_gestational_age) if default_gestational_age is not None else 28.0
        )

        # 读取文件路径列表
        data_list_path = str(resolve_project_path(data_list_path))
        if not os.path.isfile(data_list_path):
            raise FileNotFoundError(
                f"数据列表文件不存在: {data_list_path}\n"
                f"请在当前训练配置文件的 data_path 中设置正确路径。\n"
                f"文件格式: 每行一个相对于项目根目录的 .nii.gz 路径。"
            )

        lines = read_manifest_paths(data_list_path)

        self.valid_line_indices = [i for i, l in enumerate(lines) if os.path.isfile(l)]
        self.file_list = [lines[i] for i in self.valid_line_indices]
        if len(self.file_list) == 0:
            raise RuntimeError(
                f"在 {data_list_path} 中没有找到有效的文件路径。\n"
                f"请确认路径正确且文件存在。"
            )

        missing = len(lines) - len(self.file_list)
        if missing > 0:
            print(f"[MRIDataset] 警告: {missing} 个文件路径无效，已跳过")

        print(
            f"[MRIDataset] 共加载 {len(self.file_list)} 个MRI文件"
        )

        # 加载 atlas
        self.mask_list: Optional[List[str]] = None
        if mask_list_path:
            mask_list_path = str(resolve_project_path(mask_list_path))
            if not os.path.isfile(mask_list_path):
                raise FileNotFoundError(f"Mask list not found: {mask_list_path}")
            mask_lines = read_manifest_paths(mask_list_path)
            if len(mask_lines) == len(lines):
                self.mask_list = [mask_lines[i] for i in self.valid_line_indices]
            elif len(mask_lines) == len(self.file_list):
                self.mask_list = mask_lines
            else:
                raise RuntimeError(
                    "Mask list must align with either all data lines or all valid images. "
                    f"data_lines={len(lines)}, valid_images={len(self.file_list)}, masks={len(mask_lines)}"
                )
            missing_masks = [path for path in self.mask_list if not os.path.isfile(path)]
            if missing_masks:
                raise FileNotFoundError(f"Segmentation mask not found: {missing_masks[0]}")
            print(f"[MRIDataset] Segmentation masks loaded: {len(self.mask_list)}")

        self.gestational_ages: Optional[List[float]] = None
        if gestational_age_path:
            gestational_age_path = str(resolve_project_path(gestational_age_path))
            if not os.path.isfile(gestational_age_path):
                raise FileNotFoundError(f"Gestational age list not found: {gestational_age_path}")
            with open(gestational_age_path, "r", encoding="utf-8") as f:
                age_lines = [l.strip() for l in f if l.strip()]
            if len(age_lines) == len(lines):
                self.gestational_ages = [
                    _parse_age_line(age_lines[i]) for i in self.valid_line_indices
                ]
            elif len(age_lines) == len(self.file_list):
                self.gestational_ages = [_parse_age_line(l) for l in age_lines]
            else:
                raise RuntimeError(
                    "Gestational age list must align with data_path. "
                    f"data_lines={len(lines)}, valid_images={len(self.file_list)}, ages={len(age_lines)}"
                )
            print(f"[MRIDataset] Gestational ages loaded: {len(self.gestational_ages)}")
        elif default_gestational_age is not None:
            self.gestational_ages = [float(default_gestational_age)] * len(self.file_list)
            print(f"[MRIDataset] Using default gestational age: {float(default_gestational_age):.2f}")

        self.atlas_bank: Optional[GestationalAtlasBank] = None
        self.atlas: Optional[torch.Tensor] = None
        if atlas_dir:
            self.atlas_bank = GestationalAtlasBank(
                atlas_dir=atlas_dir,
                input_size=input_size,
                min_age=atlas_min_age,
                max_age=atlas_max_age,
                interpolate=atlas_interpolation,
                use_tissue_prior=crl_tissue_prior,
                preprocessed=self.atlas_preprocessed,
            )
            print(
                "[MRIDataset] Gestational CRL atlas bank enabled: "
                f"{atlas_min_age}-{atlas_max_age} weeks, interpolation={atlas_interpolation}"
            )
        else:
            atlas_path = str(resolve_project_path(atlas_path)) if atlas_path else atlas_path
            if not atlas_path or not os.path.isfile(atlas_path):
                raise FileNotFoundError(
                    "Either data.atlas_dir or a valid data.atlas_path must be provided. "
                    f"atlas_path={atlas_path}"
                )
            atlas_arr = _load_nii(
                atlas_path,
                input_size,
                normalize=not self.atlas_preprocessed,
            )
            self.atlas = torch.from_numpy(atlas_arr).unsqueeze(0)
            print(f"[MRIDataset] Fixed atlas loaded: shape={self.atlas.shape}")

        self.prob_atlas: Optional[torch.Tensor] = None
        atlas_paths = list(tissue_atlas_paths or [])
        if prob_atlas_path:
            atlas_paths.insert(0, prob_atlas_path)
        if atlas_paths:
            probability_maps = []
            for probability_path in atlas_paths:
                probability_path = str(resolve_project_path(probability_path))
                if not os.path.isfile(probability_path):
                    raise FileNotFoundError(f"Probability atlas not found: {probability_path}")
                probability_maps.append(_load_prob_nii(probability_path, input_size))
            prob_arr = np.concatenate(probability_maps, axis=0)
            self.prob_atlas = torch.from_numpy(prob_arr)
            print(f"[MRIDataset] Tissue probability atlas loaded: shape={self.prob_atlas.shape}")

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.file_list[idx]
        arr = _load_nii(path, self.input_size, normalize=not self.input_preprocessed)
        image = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, D)
        gestational_age = (
            self.gestational_ages[idx]
            if self.gestational_ages is not None
            else self.default_gestational_age
        )
        atlas_lower_age = gestational_age
        atlas_upper_age = gestational_age
        atlas_alpha = 0.0
        if self.atlas_bank is not None:
            (
                template,
                dynamic_tissue_prior,
                atlas_lower_age,
                atlas_upper_age,
                atlas_alpha,
            ) = self.atlas_bank.get(gestational_age)
        else:
            template = self.atlas.clone()
            dynamic_tissue_prior = None
        tissue_prior = (
            self.prob_atlas.clone()
            if self.prob_atlas is not None
            else dynamic_tissue_prior
        )
        mask = None
        if self.mask_list is not None:
            mask_arr = _load_mask_nii(self.mask_list[idx], self.input_size)
            mask = torch.from_numpy(mask_arr).unsqueeze(0)

        if self.augment:
            for dim in [1, 2, 3]:
                if random.random() > 0.5:
                    image = image.flip(dim)
                    template = template.flip(dim)
                    if mask is not None:
                        mask = mask.flip(dim)
                    if tissue_prior is not None:
                        tissue_prior = tissue_prior.flip(dim)

            elastic_cfg = self.augmentation_cfg.get("random_elastic", {})
            if elastic_cfg.get("enabled", False) and random.random() < float(
                elastic_cfg.get("probability", 0.5)
            ):
                grid = _random_elastic_grid(
                    image.shape[1:],
                    max_displacement_voxels=float(
                        elastic_cfg.get("max_displacement_voxels", 3.0)
                    ),
                    control_grid_size=int(elastic_cfg.get("control_grid_size", 4)),
                    smooth_steps=int(elastic_cfg.get("smooth_steps", 2)),
                )
                image = _warp_with_grid(image, grid, mode="bilinear", padding_mode="border")
                template = _warp_with_grid(template, grid, mode="bilinear", padding_mode="border")
                if mask is not None:
                    mask = _warp_with_grid(mask, grid, mode="nearest", padding_mode="zeros")
                if tissue_prior is not None:
                    tissue_prior = _warp_with_grid(
                        tissue_prior, grid, mode="bilinear", padding_mode="zeros"
                    ).clamp(0.0, 1.0)

        sample = {
            "image": image,
            "template": template,
            "image_path": path,
            "sample_index": torch.tensor(idx, dtype=torch.int64),
        }
        if self.gestational_ages is not None or self.atlas_bank is not None:
            sample["gestational_age"] = torch.tensor(gestational_age, dtype=torch.float32)
        if self.atlas_bank is not None:
            sample["atlas_lower_age"] = torch.tensor(atlas_lower_age, dtype=torch.int64)
            sample["atlas_upper_age"] = torch.tensor(atlas_upper_age, dtype=torch.int64)
            sample["atlas_interpolation_weight"] = torch.tensor(atlas_alpha, dtype=torch.float32)
        if tissue_prior is not None:
            sample["prob_atlas"] = tissue_prior
        if mask is not None:
            sample["mask"] = mask
            sample["label"] = mask
            sample["label_path"] = self.mask_list[idx]
        if tissue_prior is not None:
            sample["tissue_prior"] = tissue_prior
        return sample

    @staticmethod
    def _random_flip(x: torch.Tensor) -> torch.Tensor:
        """随机沿 x/y/z 轴翻转"""
        for dim in [1, 2, 3]:
            if random.random() > 0.5:
                x = x.flip(dim)
        return x

    @staticmethod
    def _random_flip_pair(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the same random flips to an image/mask pair."""
        for dim in [1, 2, 3]:
            if random.random() > 0.5:
                x = x.flip(dim)
                y = y.flip(dim)
        return x, y


class ManifestSegmentationDataset(Dataset):
    """Image/label manifest dataset for evaluation without fetal atlas inputs."""

    def __init__(self, data_list_path: str, mask_list_path: str, input_size: int = 64,
                 input_preprocessed: bool = True):
        self.file_list = read_manifest_paths(data_list_path)
        self.mask_list = read_manifest_paths(mask_list_path)
        if len(self.file_list) != len(self.mask_list):
            raise RuntimeError(
                f"External image/mask manifests differ: {len(self.file_list)} vs {len(self.mask_list)}"
            )
        if not self.file_list:
            raise RuntimeError("External test manifest is empty")
        for path in self.file_list + self.mask_list:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"External test file not found: {path}")
        self.input_size = int(input_size)
        self.input_preprocessed = bool(input_preprocessed)

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = _load_nii(
            self.file_list[idx], self.input_size, normalize=not self.input_preprocessed
        )
        label = _load_mask_nii(self.mask_list[idx], self.input_size)
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "label": torch.from_numpy(label).unsqueeze(0),
            "image_path": self.file_list[idx],
            "label_path": self.mask_list[idx],
            "sample_index": torch.tensor(idx, dtype=torch.int64),
        }


def build_dataset(
    data_path: str,
    atlas_path: Optional[str] = None,
    atlas_dir: Optional[str] = None,
    atlas_min_age: int = 21,
    atlas_max_age: int = 38,
    atlas_interpolation: bool = True,
    crl_tissue_prior: bool = True,
    mask_path: Optional[str] = None,
    gestational_age_path: Optional[str] = None,
    default_gestational_age: Optional[float] = None,
    prob_atlas_path: Optional[str] = None,
    tissue_atlas_paths: Optional[List[str]] = None,
    input_size: int = 64,
    augment: bool = True,
    input_preprocessed: bool = False,
    atlas_preprocessed: bool = False,
    augmentation_cfg: Optional[Dict] = None,
) -> MRIDataset:
    """工厂函数，创建 MRIDataset 实例"""
    return MRIDataset(
        data_list_path=data_path,
        atlas_path=atlas_path,
        atlas_dir=atlas_dir,
        atlas_min_age=atlas_min_age,
        atlas_max_age=atlas_max_age,
        atlas_interpolation=atlas_interpolation,
        crl_tissue_prior=crl_tissue_prior,
        mask_list_path=mask_path,
        gestational_age_path=gestational_age_path,
        default_gestational_age=default_gestational_age,
        prob_atlas_path=prob_atlas_path,
        tissue_atlas_paths=tissue_atlas_paths,
        input_size=input_size,
        augment=augment,
        input_preprocessed=input_preprocessed,
        atlas_preprocessed=atlas_preprocessed,
        augmentation_cfg=augmentation_cfg,
    )
