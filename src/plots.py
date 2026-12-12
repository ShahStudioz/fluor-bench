from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np
import pandas as pd

# Okabe-Ito palette
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "classical_otsu": {
        "label": "Classical (Otsu)",
        "short_label": "Classical\n(Otsu)",
        "color": "#D55E00",
        "linestyle": ":",
        "marker": "^",
    },
    "classical_li": {
        "label": "Classical (Rolling Ball + Li)",
        "short_label": "Classical\n(RB + Li)",
        "color": "#009E73",
        "linestyle": "--",
        "marker": "s",
    },
    "cellpose": {
        "label": "Cellpose (DL)",
        "short_label": "Cellpose\n(DL)",
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "o",
    },
}
METHOD_ORDER = ["classical_otsu", "classical_li", "cellpose"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _safe_band(
    mean: np.ndarray,
    std: np.ndarray,
    lo: float = 0.0,
    hi: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    std_clean = np.nan_to_num(std, nan=0.0)
    lower = np.maximum(mean - std_clean, lo)
    upper = mean + std_clean if hi is None else np.minimum(mean + std_clean, hi)
    return lower, upper


def plot_synthetic_snr_comparison(
    csv_path: Path,
    out_path: Path,
) -> None:
    """Plot 2x2 synthetic SNR curves across Otsu, Rolling Ball + Li, and Cellpose."""
    _configure_style()
    df = pd.read_csv(csv_path)

    agg = (
        df.groupby(["method", "photon_budget"], as_index=False)
        .agg(
            snr=("empirical_snr", "mean"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            f1_75_mean=("f1_75", "mean"),
            f1_75_std=("f1_75", "std"),
            fp_mean=("fp", "mean"),
            fp_std=("fp", "std"),
            int_err_mean=("mean_rel_intensity_error", "mean"),
            int_err_std=("mean_rel_intensity_error", "std"),
        )
        .sort_values("snr", ascending=True)
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.2))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.86, wspace=0.20, hspace=0.28)

    panel_specs = [
        (axes[0, 0], "f1_mean", "f1_std", 1.0, 0.0, 1.0, "A. Detection Accuracy (F1 @ IoU ≥ 0.50)", "F1 Score", (-0.04, 1.07)),
        (axes[0, 1], "f1_75_mean", "f1_75_std", 1.0, 0.0, 1.0, "B. Strict Boundary Fidelity (F1 @ IoU ≥ 0.75)", "F1 Score", (-0.04, 1.07)),
        (axes[1, 0], "fp_mean", "fp_std", 1.0, 0.0, None, "C. Hallucination vs. Abstention (False Positives)", "False Positives / Frame", (-5.0, 178.0)),
        (axes[1, 1], "int_err_mean", "int_err_std", 100.0, 0.0, None, "D. Quantitative Photometry (Intensity Error)", "Relative Integrated Intensity Error (%)", (-5.0, 175.0)),
    ]

    legend_handles = []
    legend_labels = []

    for panel_idx, (ax, m_col, s_col, scale, lo_clip, hi_clip, title, ylabel, ylim) in enumerate(panel_specs):
        ax.axvline(1.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)

        for method in METHOD_ORDER:
            sub = agg[agg["method"] == method].sort_values("snr", ascending=True)
            style = METHOD_STYLES[method]
            snr = sub["snr"].to_numpy(dtype=np.float64)
            mean = sub[m_col].to_numpy(dtype=np.float64) * scale
            std = sub[s_col].to_numpy(dtype=np.float64) * scale
            lo, hi = _safe_band(mean, std, lo=lo_clip, hi=hi_clip)

            (line,) = ax.plot(
                snr,
                mean,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=2.2,
                markersize=6.0,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=style["label"],
                zorder=3,
            )
            ax.fill_between(snr, lo, hi, color=style["color"], alpha=0.15, zorder=2)

            if panel_idx == 0:
                legend_handles.append(line)
                legend_labels.append(style["label"])

        ax.set_xscale("log")
        tick_vals = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        ax.xaxis.set_major_locator(FixedLocator(tick_vals))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in tick_vals]))
        ax.set_xlim(0.40, 21.0)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Empirical SNR (Low → High)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", linestyle=":", alpha=0.45, zorder=0)
        _despine(ax)

    axes[0, 0].annotate(
        "Classical cliff (SNR ≈ 1.0)\nCellpose degrades gracefully",
        xy=(1.0, 0.48),
        xytext=(2.1, 0.24),
        fontsize=8.8,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#cccccc", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.1, "connectionstyle": "arc3,rad=-0.15"},
    )

    axes[0, 1].annotate(
        "RB + Li tracks full soft PSF\nboundaries (0.96 vs. 0.45)",
        xy=(10.46, 0.95),
        xytext=(0.50, 0.83),
        fontsize=8.8,
        color="#006b4e",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f4fbf8", "ec": "#9ad5c3", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 1.1, "connectionstyle": "arc3,rad=-0.10"},
    )

    axes[1, 0].annotate(
        "Classical noise explosion\n(130–149 FP / frame)",
        xy=(0.72, 132.0),
        xytext=(2.2, 132.0),
        fontsize=8.8,
        color="#8a3b00",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff8f3", "ec": "#e6b89c", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.1},
    )
    axes[1, 0].annotate(
        "Cellpose conservative failure\n(<7 FP / frame; 0 FP on 4/5 seeds at SNR=0.47)",
        xy=(0.72, 6.6),
        xytext=(1.8, 42.0),
        fontsize=8.6,
        color="#004c7a",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f2f8fc", "ec": "#9ec5e0", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.1, "connectionstyle": "arc3,rad=0.15"},
    )

    axes[1, 1].annotate(
        "Photometry blow-up\n(84–132% error below SNR=1)",
        xy=(0.72, 84.0),
        xytext=(2.1, 112.0),
        fontsize=8.8,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#cccccc", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.1, "connectionstyle": "arc3,rad=0.12"},
    )

    fig.suptitle(
        "Synthetic Fluorescence Benchmark Across SNR (5 seeds × 30 cells; mean ± 1 SD)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
        handlelength=2.4,
        columnspacing=2.0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_bbbc039_comparison(
    csv_path: Path,
    out_path: Path,
) -> None:
    """Plot 1x3 grouped bar comparison on the 20 BBBC039 images."""
    _configure_style()
    df = pd.read_csv(csv_path)

    stats: dict[str, dict[str, tuple[float, float]]] = {}
    metrics_needed = [
        "f1",
        "f1_75",
        "mean_matched_iou",
        "abs_count_error",
        "total_errors",
        "mean_rel_area_error",
        "intensity_pearson_r",
        "runtime_ms",
    ]
    for method in METHOD_ORDER:
        sub = df[df["method"] == method]
        stats[method] = {col: (float(sub[col].mean()), float(sub[col].std())) for col in metrics_needed}

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.1))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.74, wspace=0.25)

    bar_w = 0.25
    err_kw = {"ecolor": "#333333", "elinewidth": 1.1, "capsize": 3.5, "capthick": 1.0}

    ax = axes[0]
    a_cols = ["f1", "f1_75", "mean_matched_iou"]
    a_labels = ["F1 @ 0.50", "F1 @ 0.75", "Mean IoU"]
    x_a = np.arange(len(a_cols), dtype=np.float64)
    legend_handles = []
    legend_labels = []

    for m_idx, method in enumerate(METHOD_ORDER):
        style = METHOD_STYLES[method]
        means = [stats[method][c][0] for c in a_cols]
        stds = [stats[method][c][1] for c in a_cols]
        offsets = x_a + (m_idx - 1) * bar_w
        bars = ax.bar(
            offsets,
            means,
            width=bar_w * 0.92,
            yerr=stds,
            color=style["color"],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.90,
            error_kw=err_kw,
            label=style["label"],
            zorder=3,
        )
        legend_handles.append(bars[0])
        legend_labels.append(style["label"])

        for bar, mean_v, std_v in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(mean_v + std_v, 1.04) + 0.025,
                f"{mean_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#222222",
            )

    ax.set_xticks(x_a)
    ax.set_xticklabels(a_labels)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title("A. Detection & Shape Quality", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
    _despine(ax)

    ax = axes[1]
    b_cols = ["abs_count_error", "total_errors"]
    b_labels = ["|Count Error|\n(|Pred − True|)", "Total Errors\n(FP + FN)"]
    x_b = np.arange(len(b_cols), dtype=np.float64)

    max_b_top = 0.0
    for m_idx, method in enumerate(METHOD_ORDER):
        style = METHOD_STYLES[method]
        means = [stats[method][c][0] for c in b_cols]
        stds = [stats[method][c][1] for c in b_cols]
        lower_err = [min(m, s) for m, s in zip(means, stds)]
        offsets = x_b + (m_idx - 1) * bar_w
        bars = ax.bar(
            offsets,
            means,
            width=bar_w * 0.92,
            yerr=[lower_err, stds],
            color=style["color"],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.90,
            error_kw=err_kw,
            zorder=3,
        )
        for bar, mean_v, std_v in zip(bars, means, stds):
            top = mean_v + std_v
            max_b_top = max(max_b_top, top)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top + 0.9,
                f"{mean_v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#222222",
            )

    ax.set_xticks(x_b)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0.0, max_b_top * 1.16)
    ax.set_ylabel("Cells / Image (Lower is Better)")
    ax.set_title("B. Error Breakdown", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
    _despine(ax)

    ax = axes[2]
    x_c = np.arange(len(METHOD_ORDER), dtype=np.float64)
    c_means = [stats[m]["mean_rel_area_error"][0] * 100.0 for m in METHOD_ORDER]
    c_stds = [stats[m]["mean_rel_area_error"][1] * 100.0 for m in METHOD_ORDER]
    c_lower = [min(m, s) for m, s in zip(c_means, c_stds)]
    c_colors = [METHOD_STYLES[m]["color"] for m in METHOD_ORDER]
    c_labels = [METHOD_STYLES[m]["short_label"] for m in METHOD_ORDER]

    bars = ax.bar(
        x_c,
        c_means,
        width=0.52,
        yerr=[c_lower, c_stds],
        color=c_colors,
        edgecolor="#222222",
        linewidth=0.6,
        alpha=0.90,
        error_kw=err_kw,
        zorder=3,
    )

    max_c_top = 0.0
    for bar, method, mean_v, std_v in zip(bars, METHOD_ORDER, c_means, c_stds):
        rt_sec = stats[method]["runtime_ms"][0] / 1000.0
        pearson_r = stats[method]["intensity_pearson_r"][0]
        top = mean_v + std_v
        max_c_top = max(max_c_top, top)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + 0.9,
            f"{mean_v:.1f}%\n{rt_sec:.1f}s/img | r={pearson_r:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
            linespacing=1.25,
        )

    ax.set_xticks(x_c)
    ax.set_xticklabels(c_labels)
    ax.set_xlim(-0.62, 2.62)
    ax.set_ylim(0.0, max_c_top * 1.28)
    ax.set_ylabel("Relative Area Error (%)")
    ax.set_title("C. Area Error, Speed & Photometry", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)
    _despine(ax)

    fig.suptitle(
        "Real Microscopy Validation on BBBC039 (20 Hoechst U2OS Nuclei Images; mean ± 1 SD)",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=3,
        frameon=False,
        columnspacing=2.0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"

    fig1_path = results_dir / "fig1_synthetic_snr_comparison.png"
    fig2_path = results_dir / "fig2_bbbc039_comparison.png"

    plot_synthetic_snr_comparison(results_dir / "synthetic_benchmark.csv", fig1_path)
    print(f"Saved {fig1_path}")

    plot_bbbc039_comparison(results_dir / "bbbc039_benchmark.csv", fig2_path)
    print(f"Saved {fig2_path}")
