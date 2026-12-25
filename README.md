# MDDSS

面向胎儿脑影像的掩膜形变动态自监督分割方法  
Masked Deformation Dynamic Self-Supervised Segmentation for Fetal Brain MRI

This repository implements the study on FeTA 2.4 with CRL fetal atlases.
All methods share a four-stage 3D U-Net backbone with channels 16, 32, 64 and 128.
The model predicts seven tissues and background from 64³ inputs.

| Module | Implementation |
| --- | --- |
| A · Gestational-age weighting | `models/innovation1/gestational_weighting.py`, `mdm.py` |
| B · Tissue-dependent deformation regularization | `models/innovation1/tissue_deformation_regularization.py`, `mdm.py` |
| C · Tissue-guided masking curriculum | `models/innovation1/mask_curriculum.py`, `mdm.py` |
| D · Trusted deformation augmentation | `models/innovation1/trusted_deformation_augmentation.py` |

## 1. Environment

Run commands from the repository root. The local CPU smoke test used Python 3.8.20
and PyTorch 2.4.1+cu121. Install a PyTorch build appropriate for your hardware
and the remaining dependencies in an isolated environment.

```bash
python -m pip install -r requirements.txt
```

## 2. Inputs

Obtain FeTA 2.4 (80 cases) and the 21–38 week CRL 2017v3 fetal atlas separately.
The source-only package excludes medical images, checkpoints, subject identifiers,
manuscripts and third-party repositories.

For raw inputs, check `input_root` and `atlas_input_root` in
`configs/preprocessing_config.json` and run the following once.
Skip this step when the preprocessed data are already present.

```bash
python -m datasets.preprocess_feta --config configs/preprocessing_config.json
```

The runtime expects the following paths.

```text
data/feta_2.4_preprocessed/manifests/mri_list.txt
data/feta_2.4_preprocessed/manifests/mask_list.txt
data/feta_2.4_preprocessed/manifests/gestational_age.txt
data/CRL_FetalBrainAtlas_2017v3_preprocessed/
data/splits/feta_kfold_k5_fold{1..5}.json
```

Keep existing splits. If missing, the loader creates them from the input manifest.
Verify the case list before comparing results. Each fold uses 48 training, 16 validation
and 16 test subjects with seed 42. Self-supervised training uses an empty label path.

For the three adapted comparisons, place the source repositories in the root with
their LICENSE files. See [source checksums](models/baselines/SOURCES.sha256).
The full MDDSS run can be started without these comparison repositories.

| Method | Local directory | Required code |
| --- | --- | --- |
| [Models Genesis](https://github.com/MrGiovanni/ModelsGenesis) | ModelsGenesis-master | pytorch/utils.py |
| [TransVW](https://github.com/fhaghighi/TransVW) | TransVW-master | pytorch/utils/purturbation.py |
| MoCo v3 3D | moco-v3-3d-main | moco/builder.py and transforms/from_fmcib.py |

The MoCo comparison requires the 3D adaptation with both files above. The local
snapshot does not establish a verified upstream URL for that adaptation.
Retain the original licenses and check the file hashes before reproducing comparisons.

## 3. Run the study

The frozen parameters are in `configs/base/innovation1_j1_final_base.json`.
Run the following previews before allocating GPU time. They do not start training.

```bash
python -m experiments.parallel_runner --config configs/runtime/parallel_innovation1_final_cv.json --dry-run
python -m experiments.parallel_runner --config configs/runtime/parallel_innovation1_formal_ablation_comparison.json --dry-run
```

To train, run these commands in order. The second stage reuses the complete model's
pretraining checkpoint for the corresponding fold of the no-D ablation.

```bash
python -m experiments.parallel_runner --config configs/runtime/parallel_innovation1_final_cv.json
python -m experiments.parallel_runner --config configs/runtime/parallel_innovation1_formal_ablation_comparison.json
```

The first command schedules 5 MDDSS runs and the second schedules 35 ablation and
35 comparison runs. Shared rows in Tables 2 and 3 reference the same results.
The original MoCo pretraining configuration uses batch size 2. MDDSS uses 1.
New runs go to `outputs/reproduction/`. Keep `outputs/formal/` for historical evidence.

## 4. Statistics and figures

After all 75 runs finish, compute statistics on the new results.

```bash
python -m experiments.aggregate_results --root outputs/reproduction --out outputs/reproduction/v1_statistics.json
```

For a local copy with archived per-case results, use `python -m experiments.aggregate_results`.
This reads `outputs/formal/` and writes `outputs/v1_statistics.json`.
The historical five-fold mean Dice is 74.82% with sample SD 3.49 percentage points.
HD95 is 3.19 ± 0.56 mm and ASSD is 1.16 ± 0.20 mm.

The analysis pairs the same 80 subjects and reports Friedman tests and two-sided
Wilcoxon signed-rank tests. Holm adjustment is computed separately per metric.
The four leave-one-module-out tests appear under `leave_one_out_holm`. The larger
family of seven ablation comparisons appears under `holm_p`. Tissue distances use
finite values within each fold and report the number of valid observations.

```bash
python scripts/figures/draw_horizontal_dice_comparison.py
python scripts/figures/draw_fold3_segmentation_comparison.py
```

Figure 5 uses the included nine-method summary CSV. Figure 6 requires local
`assets/figures/fold3_sub041_comparison_tiles.npz`, which is excluded from the
source-only package. Both scripts need appropriate fonts and write to
`outputs/reproduction/figures/`. These commands redraw saved figure inputs.
They do not produce new subject predictions.
