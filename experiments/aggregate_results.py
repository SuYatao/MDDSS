"""V1 fold summaries and paired tests from original per-case FeTA results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

FULL = "i1_final_5fold"
BASE = "i1_ablation_baseline"
ABC = "i1_ablation_no_trusted_aug"
COMPARE = ["cmp_random", "cmp_ae", "cmp_mae", "cmp_simmim", "cmp_moco_official_lw",
           "cmp_genesis_official_lw", "cmp_transvw_official_lw", BASE, ABC, FULL]
ABLATE = [BASE, "i1_ablation_only_a", "i1_ablation_a_b", "i1_ablation_no_ga",
          "i1_ablation_no_tissue_reg", "i1_ablation_no_curriculum", ABC, FULL]
METRICS = ["dice", "hd95_mm", "assd_mm", "boundary_dice"]
TISSUES = ["external_csf", "cortical_gray_matter", "white_matter", "ventricles",
           "cerebellum", "deep_gray_matter", "brainstem"]


def holm(values):
    keys = sorted(values, key=values.get)
    peak = 0.0
    result = {}
    for index, key in enumerate(keys):
        peak = max(peak, (len(keys) - index) * values[key])
        result[key] = min(1.0, peak)
    return result


def read_results(root):
    results = {}
    for path in sorted(root.glob("*/*_fold?_seed42/segmentation/**/per_case_metrics.csv")):
        run = path.relative_to(root).parts[1]
        method, fold = run.rsplit("_fold", 1)
        if method not in COMPARE + ABLATE:
            continue
        fold = int(fold.split("_")[0])
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = (fold, row["case_id"])
                group = results.setdefault(method, {})
                if key in group:
                    raise ValueError(f"Repeated subject in {run}")
                group[key] = row
    keys = sorted(results[FULL])
    if len({k[1] for k in keys}) != 80 or [k[0] for k in keys] != sorted(list(range(1, 6)) * 16):
        raise ValueError("Expected 80 distinct subjects across five 16-case test folds")
    for method in set(COMPARE + ABLATE):
        if sorted(results[method]) != keys:
            raise ValueError(f"Fold or subject mismatch in {method}")
    return {m: [rows[key] for key in keys] for m, rows in results.items()}


def summarize(x, metric):
    x = x.reshape(5, 16) * (100 if "dice" in metric else 1)
    folds = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=1)
    return dict(mean=float(folds.mean()), sd=float(folds.std(ddof=1)),
                valid=int(np.isfinite(x).sum()), folds=folds.tolist())


def paired(x, y):
    if not np.all(np.isfinite(x + y)):
        raise ValueError("Paired test requires complete observations")
    return float(wilcoxon(x, y, alternative="two-sided").pvalue) if np.any(x != y) else 1.0


def analyze(root):
    rows = read_results(root)

    def vector(method, key):
        return np.array([float(row[key]) for row in rows[method]])

    table1 = {t: {m: summarize(vector(FULL, m + "_" + t), m) for m in METRICS}
              for t in TISSUES}
    report = {"table1": table1}
    for table, methods in [("table2", COMPARE), ("table3", ABLATE)]:
        report[table] = {}
        for metric in METRICS:
            x = {m: vector(m, "mean_" + metric) for m in methods}
            p = {m: paired(x[FULL], x[m]) for m in methods if m != FULL}
            report[table][metric] = dict(
                summary={m: summarize(x[m], metric) for m in methods},
                friedman_p=float(friedmanchisquare(*x.values()).pvalue),
                wilcoxon_p=p, holm_p=holm(p))
            if table == "table3":
                # V1 reports the family of four leave-one-module-out contrasts.
                report[table][metric]["leave_one_out_holm"] = holm(
                    {m: p[m] for m in ABLATE[3:7]})
    tissue_p = {t: paired(vector(FULL, "dice_" + t),
                          vector("cmp_transvw_official_lw", "dice_" + t)) for t in TISSUES}
    report["transvw_tissue_dice_holm"] = holm(tissue_p)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/formal"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v1_statistics.json"))
    args = parser.parse_args()
    report = analyze(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for metric in METRICS:
        print(metric, report["table2"][metric]["summary"][FULL])
        print("Leave-one-module-out Holm", report["table3"][metric]["leave_one_out_holm"])
    print(report["transvw_tissue_dice_holm"])
