"""Detailed FeTA internal-test evaluator and prediction exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import torch

from experiments.evaluators.common import (
    aggregate_rows,
    effective_spacing_mm,
    multiclass_case_metrics,
    restore_and_save_prediction,
)
from experiments.evaluators.visualization_exporter import (
    save_deformation_diagnostics,
    save_segmentation_panel,
)


@torch.no_grad()
def evaluate_feta(
    model,
    loader,
    device,
    tissue_names: Sequence[str],
    output_dir: str,
    boundary_tolerance_mm: float = 1.0,
    save_predictions: bool = True,
    max_visualizations: int = 5,
) -> Dict:
    model.eval()
    rows = []
    prediction_dir = Path(output_dir) / "predictions" / "feta_internal_test"
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"]
        tissue_prior = batch.get("tissue_prior")
        if tissue_prior is not None:
            tissue_prior = tissue_prior.to(device, non_blocking=True)
        output = model(image, tissue_prior=tissue_prior)
        logits = output["logits"]
        predictions = logits.argmax(dim=1).cpu().numpy()
        targets = target[:, 0].cpu().numpy() if target.ndim == 5 else target.cpu().numpy()
        image_paths = list(batch["image_path"])
        label_paths = list(batch["label_path"])
        gestational_ages = batch.get("gestational_age")
        if torch.is_tensor(gestational_ages):
            gestational_ages = gestational_ages.detach().cpu().view(-1).tolist()
        elif isinstance(gestational_ages, (int, float)):
            gestational_ages = [float(gestational_ages)]
        for index, (prediction, truth, image_path, label_path) in enumerate(
            zip(predictions, targets, image_paths, label_paths)
        ):
            spacing = effective_spacing_mm(label_path, prediction.shape)
            row = {
                "case_id": Path(image_path).name.replace(".nii.gz", ""),
                "image_path": image_path,
                "label_path": label_path,
                "spacing_x_mm": spacing[0],
                "spacing_y_mm": spacing[1],
                "spacing_z_mm": spacing[2],
            }
            if isinstance(gestational_ages, (list, tuple)) and index < len(gestational_ages):
                row["gestational_age"] = float(gestational_ages[index])
            row.update(
                multiclass_case_metrics(
                    prediction,
                    truth,
                    class_names=tissue_names,
                    spacing_mm=spacing,
                    boundary_tolerance_mm=boundary_tolerance_mm,
                )
            )
            rows.append(row)
            if save_predictions:
                output_path = prediction_dir / f"{row['case_id']}_prediction.nii.gz"
                restore_and_save_prediction(prediction, label_path, output_path)
            if len(rows) <= max(int(max_visualizations), 0):
                image_array = image[index, 0].detach().cpu().numpy()
                figure_root = Path(output_dir) / "figures" / "qualitative" / "feta_internal_test"
                save_segmentation_panel(
                    image_array,
                    truth,
                    prediction,
                    figure_root / f"{row['case_id']}.png",
                    row["case_id"],
                )
                diagnostic_path = (
                    Path(output_dir) / "diagnostics" / "feta_internal_test" / f"{row['case_id']}.npz"
                )
                save_deformation_diagnostics(
                    output,
                    index,
                    diagnostic_path,
                )
    return {"dataset": "FeTA-2.4", "role": "internal_test", "summary": aggregate_rows(rows), "rows": rows}
