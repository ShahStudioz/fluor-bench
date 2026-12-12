"""Instance-segmentation and quantitative measurement metrics for fluorescence microscopy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr


@dataclass
class EvaluationResult:
    """Quantitative detection, shape, and measurement evaluation for one frame."""

    n_gt: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    f1_75: float
    mean_matched_iou: float
    count_error: int
    abs_count_error: int
    mean_rel_area_error: float
    mean_rel_intensity_error: float
    intensity_pearson_r: float

    def to_dict(self) -> dict[str, Any]:
        """Return metrics as a flat dictionary suitable for DataFrame logging."""
        return asdict(self)


def compute_iou_matrix(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (N, M) pairwise IoU between ground-truth and predicted instance masks.

    Uses vectorized `np.bincount` over encoded foreground label pairs with no nested loops.

    Returns:
        iou_matrix: float64 array of shape (N, M).
        gt_ids: sorted 1D array of unique positive ground-truth cell IDs (length N).
        pred_ids: sorted 1D array of unique positive predicted cell IDs (length M).
    """
    gt_flat = gt_mask.ravel()
    pred_flat = pred_mask.ravel()

    gt_ids = np.unique(gt_flat)
    gt_ids = gt_ids[gt_ids > 0]
    pred_ids = np.unique(pred_flat)
    pred_ids = pred_ids[pred_ids > 0]

    n_gt = int(gt_ids.size)
    n_pred = int(pred_ids.size)
    if n_gt == 0 or n_pred == 0:
        return np.empty((n_gt, n_pred), dtype=np.float64), gt_ids, pred_ids

    # Map arbitrary positive instance IDs to compact 1..N and 1..M indices (0 stays background).
    gt_lut = np.zeros(int(gt_ids[-1]) + 1, dtype=np.int64)
    gt_lut[gt_ids] = np.arange(1, n_gt + 1, dtype=np.int64)
    pred_lut = np.zeros(int(pred_ids[-1]) + 1, dtype=np.int64)
    pred_lut[pred_ids] = np.arange(1, n_pred + 1, dtype=np.int64)

    gt_idx = gt_lut[gt_flat]
    pred_idx = pred_lut[pred_flat]

    gt_areas = np.bincount(gt_idx, minlength=n_gt + 1)[1:].astype(np.float64)
    pred_areas = np.bincount(pred_idx, minlength=n_pred + 1)[1:].astype(np.float64)

    both_fg = (gt_idx > 0) & (pred_idx > 0)
    inter = np.zeros((n_gt, n_pred), dtype=np.float64)
    if np.any(both_fg):
        pair_code = (gt_idx[both_fg] - 1) * n_pred + (pred_idx[both_fg] - 1)
        counts = np.bincount(pair_code, minlength=n_gt * n_pred)
        inter = counts.reshape(n_gt, n_pred).astype(np.float64)

    union = gt_areas[:, None] + pred_areas[None, :] - inter
    iou_matrix = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
    return iou_matrix, gt_ids, pred_ids


def evaluate_segmentation(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    photon_budget: float | None = None,
    iou_threshold: float = 0.5,
) -> EvaluationResult:
    """Evaluate predicted instances and cell measurements against ground truth.

    Notes on intensity scaling:
        `generator.py` stores `gt_df["integrated_intensity"]` in unscaled `clean_signal`
        units, while `classical.py` integrates `bg_subtracted` in photon-count units
        (scaled by `photon_budget`). Pass `photon_budget` to align units before computing
        relative integrated intensity error.
    """
    iou_matrix, gt_ids, pred_ids = compute_iou_matrix(gt_mask, pred_mask)
    n_gt = int(gt_ids.size)
    n_pred = int(pred_ids.size)

    if n_gt > 0 and n_pred > 0:
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        assigned_ious = iou_matrix[row_ind, col_ind]

        tp_mask = assigned_ious >= iou_threshold
        tp_rows = row_ind[tp_mask]
        tp_cols = col_ind[tp_mask]
        tp_ious = assigned_ious[tp_mask]

        tp = int(tp_ious.size)
        tp_75 = int(np.sum(assigned_ious >= 0.75))
    else:
        tp_rows = np.empty(0, dtype=np.int64)
        tp_cols = np.empty(0, dtype=np.int64)
        tp_ious = np.empty(0, dtype=np.float64)
        tp = 0
        tp_75 = 0

    fp = n_pred - tp
    fn = n_gt - tp

    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    f1_75 = (2.0 * tp_75 / (n_gt + n_pred)) if (n_gt + n_pred) > 0 else 0.0
    mean_matched_iou = float(tp_ious.mean()) if tp > 0 else 0.0

    count_error = n_pred - n_gt
    abs_count_error = abs(count_error)

    if tp > 0:
        matched_gt_ids = gt_ids[tp_rows]
        matched_pred_ids = pred_ids[tp_cols]

        gt_indexed = gt_df.set_index("cell_id")
        pred_indexed = pred_df.set_index("cell_id")

        gt_areas = gt_indexed.loc[matched_gt_ids, "area_px"].to_numpy(dtype=np.float64)
        pred_areas = pred_indexed.loc[matched_pred_ids, "area_px"].to_numpy(dtype=np.float64)
        valid_area = gt_areas > 0.0
        mean_rel_area_error = (
            float(np.mean(np.abs(pred_areas[valid_area] - gt_areas[valid_area]) / gt_areas[valid_area]))
            if np.any(valid_area)
            else float("nan")
        )

        intensity_scale = float(photon_budget) if photon_budget is not None else 1.0
        gt_ints = (
            gt_indexed.loc[matched_gt_ids, "integrated_intensity"].to_numpy(dtype=np.float64)
            * intensity_scale
        )
        pred_ints = pred_indexed.loc[matched_pred_ids, "integrated_intensity"].to_numpy(
            dtype=np.float64
        )
        valid_int = gt_ints > 0.0
        mean_rel_intensity_error = (
            float(np.mean(np.abs(pred_ints[valid_int] - gt_ints[valid_int]) / gt_ints[valid_int]))
            if np.any(valid_int)
            else float("nan")
        )

        if tp >= 3 and np.ptp(gt_ints) > 0.0 and np.ptp(pred_ints) > 0.0:
            intensity_pearson_r = float(pearsonr(gt_ints, pred_ints).statistic)
        else:
            intensity_pearson_r = float("nan")
    else:
        mean_rel_area_error = float("nan")
        mean_rel_intensity_error = float("nan")
        intensity_pearson_r = float("nan")

    return EvaluationResult(
        n_gt=n_gt,
        n_pred=n_pred,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        f1_75=f1_75,
        mean_matched_iou=mean_matched_iou,
        count_error=count_error,
        abs_count_error=abs_count_error,
        mean_rel_area_error=mean_rel_area_error,
        mean_rel_intensity_error=mean_rel_intensity_error,
        intensity_pearson_r=intensity_pearson_r,
    )


def _plot_sweep_metrics(
    raw_df: pd.DataFrame,
    out_path: Path,
    n_seeds: int,
    n_cells: int,
) -> None:
    """Save a publication-clean 2x2 summary figure of classical segmentation vs. SNR."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator

    grouped = raw_df.groupby("photon_budget", as_index=False)
    stats = grouped.agg(
        snr_mean=("empirical_snr", "mean"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        f1_75_mean=("f1_75", "mean"),
        f1_75_std=("f1_75", "std"),
        iou_mean=("mean_matched_iou", "mean"),
        iou_std=("mean_matched_iou", "std"),
        abs_cnt_mean=("abs_count_error", "mean"),
        abs_cnt_std=("abs_count_error", "std"),
        tot_err_mean=("total_errors", "mean"),
        tot_err_std=("total_errors", "std"),
        area_err_mean=("mean_rel_area_error", "mean"),
        area_err_std=("mean_rel_area_error", "std"),
        int_err_mean=("mean_rel_intensity_error", "mean"),
        int_err_std=("mean_rel_intensity_error", "std"),
    ).sort_values("snr_mean", ascending=True)

    snr = stats["snr_mean"].to_numpy(dtype=np.float64)

    def _band(mean: np.ndarray, std: np.ndarray, lo: float = 0.0, hi: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        std_clean = np.nan_to_num(std, nan=0.0)
        lower = np.maximum(mean - std_clean, lo)
        upper = mean + std_clean if hi is None else np.minimum(mean + std_clean, hi)
        return lower, upper

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), constrained_layout=True)

    c_blue = "#1f77b4"
    c_orange = "#d95f02"
    c_teal = "#1b9e77"
    c_crimson = "#c0392b"

    # Panel 1: Detection Accuracy vs. SNR (F1@0.5 and F1@0.75)
    ax = axes[0, 0]
    f1_m, f1_s = stats["f1_mean"].to_numpy(), stats["f1_std"].to_numpy()
    f175_m, f175_s = stats["f1_75_mean"].to_numpy(), stats["f1_75_std"].to_numpy()
    lo, hi = _band(f1_m, f1_s, lo=0.0, hi=1.0)
    ax.plot(snr, f1_m, "-o", color=c_blue, lw=2.0, ms=5.5, label="F1 (IoU ≥ 0.50)")
    ax.fill_between(snr, lo, hi, color=c_blue, alpha=0.18)
    lo, hi = _band(f175_m, f175_s, lo=0.0, hi=1.0)
    ax.plot(snr, f175_m, "--s", color=c_orange, lw=2.0, ms=5.0, label="F1 (IoU ≥ 0.75)")
    ax.fill_between(snr, lo, hi, color=c_orange, alpha=0.18)
    ax.set_title("Detection Accuracy vs. SNR")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, loc="lower right")

    # Panel 2: Shape Quality vs. SNR (Mean Matched IoU)
    ax = axes[0, 1]
    iou_m, iou_s = stats["iou_mean"].to_numpy(), stats["iou_std"].to_numpy()
    lo, hi = _band(iou_m, iou_s, lo=0.0, hi=1.0)
    ax.plot(snr, iou_m, "-o", color=c_teal, lw=2.0, ms=5.5, label="Mean Matched IoU")
    ax.fill_between(snr, lo, hi, color=c_teal, alpha=0.20)
    ax.set_title("Shape Quality vs. SNR")
    ax.set_ylabel("Mean Matched IoU")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, loc="lower right")

    # Panel 3: Why Raw Counts Mislead (|Pred - True| vs. FP + FN)
    ax = axes[1, 0]
    cnt_m, cnt_s = stats["abs_cnt_mean"].to_numpy(), stats["abs_cnt_std"].to_numpy()
    err_m, err_s = stats["tot_err_mean"].to_numpy(), stats["tot_err_std"].to_numpy()
    lo, hi = _band(cnt_m, cnt_s, lo=0.0)
    ax.plot(snr, cnt_m, "-o", color=c_blue, lw=2.0, ms=5.5, label="|Pred − True| Count Error")
    ax.fill_between(snr, lo, hi, color=c_blue, alpha=0.18)
    lo, hi = _band(err_m, err_s, lo=0.0)
    ax.plot(snr, err_m, "-s", color=c_crimson, lw=2.0, ms=5.5, label="Total Detection Errors (FP + FN)")
    ax.fill_between(snr, lo, hi, color=c_crimson, alpha=0.18)
    ax.set_title("Why Raw Counts Mislead")
    ax.set_ylabel("Error Count (Cells / Frame)")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="upper right")

    # Panel 4: Quantitative Measurement Error vs. SNR (% Area and % Intensity Error)
    ax = axes[1, 1]
    area_m = stats["area_err_mean"].to_numpy() * 100.0
    area_s = stats["area_err_std"].to_numpy() * 100.0
    int_m = stats["int_err_mean"].to_numpy() * 100.0
    int_s = stats["int_err_std"].to_numpy() * 100.0
    lo, hi = _band(area_m, area_s, lo=0.0)
    ax.plot(snr, area_m, "-o", color=c_teal, lw=2.0, ms=5.5, label="Relative Area Error (%)")
    ax.fill_between(snr, lo, hi, color=c_teal, alpha=0.18)
    lo, hi = _band(int_m, int_s, lo=0.0)
    ax.plot(snr, int_m, "--s", color=c_orange, lw=2.0, ms=5.0, label="Relative Intensity Error (%)")
    ax.fill_between(snr, lo, hi, color=c_orange, alpha=0.18)
    ax.set_title("Quantitative Measurement Error vs. SNR")
    ax.set_ylabel("Mean Relative Error (%)")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="upper right")

    # Consistent log-SNR x-axis styling across all 4 panels (low SNR -> high SNR).
    use_log = bool(np.all(snr > 0.0))
    tick_vals = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    for ax in axes.ravel():
        if use_log:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(tick_vals))
            ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tick_vals]))
        ax.set_xlabel("Empirical SNR (Low → High)")
        ax.grid(True, which="major", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Classical Rolling-Ball + Li Watershed Benchmark vs. SNR ({n_seeds} seeds × {n_cells} cells; mean ± 1 SD)",
        fontsize=12.5,
        fontweight="bold",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from src.classical import segment_classical
    from src.generator import generate_synthetic_sample

    photon_budgets = [350.0, 180.0, 100.0, 55.0, 30.0, 18.0, 10.0, 6.0]
    seeds = [10, 20, 30, 40, 50]
    n_cells = 30

    rows: list[dict[str, Any]] = []
    for budget in photon_budgets:
        for seed in seeds:
            sample = generate_synthetic_sample(
                seed=seed,
                n_cells=n_cells,
                photon_budget=budget,
            )
            seg = segment_classical(sample.image)
            ev = evaluate_segmentation(
                gt_mask=sample.instance_mask,
                pred_mask=seg.instance_mask,
                gt_df=sample.ground_truth_df,
                pred_df=seg.measurements_df,
                photon_budget=budget,
            )
            row = {
                "photon_budget": budget,
                "seed": seed,
                "empirical_snr": sample.empirical_snr,
                **ev.to_dict(),
                "total_errors": ev.fp + ev.fn,
            }
            rows.append(row)

    results_df = pd.DataFrame(rows)
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "results" / "classical_sweep.csv"
    fig_path = project_root / "results" / "day3_classical_metrics.png"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(csv_path, index=False)

    summary_df = (
        results_df.groupby("photon_budget", as_index=False)
        .agg(
            empirical_snr=("empirical_snr", "mean"),
            f1=("f1", "mean"),
            f1_75=("f1_75", "mean"),
            mean_matched_iou=("mean_matched_iou", "mean"),
            abs_count_error=("abs_count_error", "mean"),
            fp_plus_fn=("total_errors", "mean"),
            mean_rel_area_error=("mean_rel_area_error", "mean"),
            mean_rel_intensity_error=("mean_rel_intensity_error", "mean"),
            intensity_pearson_r=("intensity_pearson_r", "mean"),
        )
        .sort_values("photon_budget", ascending=False)
    )

    print("Classical Segmentation Multi-Seed Sweep (5 seeds x 30 cells per photon budget):")
    print(
        summary_df.rename(columns={"fp_plus_fn": "fp + fn"}).to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )
    print(f"\nSaved raw sweep results to {csv_path}")

    _plot_sweep_metrics(results_df, fig_path, n_seeds=len(seeds), n_cells=n_cells)
    print(f"Saved metrics figure to {fig_path}")
