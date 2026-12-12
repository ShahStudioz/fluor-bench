"""Classical fluorescence microscopy cell segmentation and quantification pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.ndimage import label as ndi_label
from skimage.feature import peak_local_max
from skimage.filters import threshold_li, threshold_otsu
from skimage.measure import label as sk_label
from skimage.measure import regionprops
from skimage.restoration import rolling_ball
from skimage.segmentation import watershed

_MEASUREMENT_COLUMNS = [
    "cell_id",
    "centroid_y",
    "centroid_x",
    "area_px",
    "integrated_intensity",
    "mean_intensity",
]


@dataclass
class SegmentationResult:
    """Output bundle for classical cell segmentation and intensity quantification."""

    instance_mask: np.ndarray
    measurements_df: pd.DataFrame
    bg_subtracted: np.ndarray
    binary_mask: np.ndarray
    params: dict[str, Any]


def subtract_background(
    image: np.ndarray,
    bg_radius: int = 30,
    presmooth_sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate uneven illumination background with a rolling ball and subtract it.

    Pre-smoothing the copy passed to `rolling_ball` (following standard ImageJ/Fiji
    practice) prevents single-pixel shot-noise minima from dragging the morphological
    background surface downward while preserving the raw unsmoothed signal for
    subtraction and downstream intensity quantification.

    Returns:
        bg_subtracted: float32 background-subtracted image clipped to >= 0.0.
        estimated_bg: float32 rolling-ball background estimate.
    """
    image_f64 = image.astype(np.float64, copy=False)
    if bg_radius > 0:
        ball_input = (
            gaussian_filter(image_f64, sigma=presmooth_sigma)
            if presmooth_sigma > 0.0
            else image_f64
        )
        estimated_bg = rolling_ball(ball_input, radius=bg_radius)
    else:
        estimated_bg = np.zeros_like(image_f64)

    bg_subtracted = np.clip(image_f64 - estimated_bg, 0.0, None).astype(np.float32)
    return bg_subtracted, estimated_bg.astype(np.float32)


def _compute_threshold(smoothed: np.ndarray, method: str) -> float:
    """Compute a global foreground threshold using Li or Otsu."""
    method_norm = method.lower()
    if method_norm == "li":
        return float(threshold_li(smoothed))
    if method_norm == "otsu":
        return float(threshold_otsu(smoothed))
    raise ValueError(f"Unsupported threshold_method={method!r}; expected 'li' or 'otsu'.")


def _remove_small_components(binary_mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Filter out connected foreground components smaller than `min_area_px`."""
    labeled = sk_label(binary_mask, connectivity=2)
    if labeled.max() == 0:
        return np.zeros(binary_mask.shape, dtype=bool)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    keep = counts >= min_area_px
    return keep[labeled]


def _filter_and_relabel(label_image: np.ndarray, min_area_px: int) -> np.ndarray:
    """Drop labeled regions smaller than `min_area_px` and relabel sequentially 1..M."""
    if label_image.max() == 0:
        return np.zeros(label_image.shape, dtype=np.int32)

    counts = np.bincount(label_image.ravel())
    counts[0] = 0
    valid_ids = np.flatnonzero(counts >= min_area_px)
    if valid_ids.size == 0:
        return np.zeros(label_image.shape, dtype=np.int32)

    remap = np.zeros(counts.size, dtype=np.int32)
    remap[valid_ids] = np.arange(1, valid_ids.size + 1, dtype=np.int32)
    return remap[label_image]


def _measure_instances(
    instance_mask: np.ndarray,
    intensity_image: np.ndarray,
) -> pd.DataFrame:
    """Quantify morphology and fluorescence intensity for each segmented cell."""
    props = regionprops(instance_mask, intensity_image=intensity_image)
    if not props:
        return pd.DataFrame(columns=_MEASUREMENT_COLUMNS)

    rows: list[dict[str, Any]] = []
    for prop in props:
        area_px = int(prop.area)
        cy, cx = prop.centroid
        integrated = float(prop.image_intensity[prop.image].sum(dtype=np.float64))
        rows.append(
            {
                "cell_id": int(prop.label),
                "centroid_y": float(cy),
                "centroid_x": float(cx),
                "area_px": area_px,
                "integrated_intensity": integrated,
                "mean_intensity": integrated / area_px,
            }
        )
    return pd.DataFrame(rows, columns=_MEASUREMENT_COLUMNS)


def segment_classical(
    image: np.ndarray,
    smooth_sigma: float = 1.0,
    bg_radius: int = 30,
    min_distance: int = 7,
    min_area_px: int = 25,
    threshold_method: str = "li",
) -> SegmentationResult:
    """Run classical Rolling-Ball + Li/Otsu + distance-transform watershed segmentation."""
    method_norm = threshold_method.lower()
    if method_norm not in ("li", "otsu"):
        raise ValueError(
            f"Unsupported threshold_method={threshold_method!r}; expected 'li' or 'otsu'."
        )

    # Step A: Uneven background estimation and subtraction via rolling ball.
    bg_subtracted, _ = subtract_background(image, bg_radius=bg_radius)

    # Step B: Light Gaussian denoising for segmentation only.
    bg_f64 = bg_subtracted.astype(np.float64, copy=False)
    smoothed = gaussian_filter(bg_f64, sigma=smooth_sigma) if smooth_sigma > 0.0 else bg_f64

    # Step C: Thresholding, hole filling, and noise-speck removal.
    if float(smoothed.max()) > float(smoothed.min()):
        threshold = _compute_threshold(smoothed, method=method_norm)
        binary_mask = smoothed > threshold
        binary_mask = binary_fill_holes(binary_mask)
        binary_mask = _remove_small_components(binary_mask, min_area_px=min_area_px)
    else:
        threshold = 0.0
        binary_mask = np.zeros(image.shape, dtype=bool)

    # Step D: Distance-transform watershed splitting of touching cells.
    if np.any(binary_mask):
        dist = distance_transform_edt(binary_mask)
        dist_smooth = gaussian_filter(dist, sigma=1.0)
        coords = peak_local_max(
            dist_smooth,
            min_distance=min_distance,
            labels=binary_mask,
        )
        if coords.size > 0:
            peak_mask = np.zeros(binary_mask.shape, dtype=bool)
            peak_mask[tuple(coords.T)] = True
            markers, _ = ndi_label(peak_mask)
            ws_labels = watershed(-dist_smooth, markers, mask=binary_mask)
            instance_mask = _filter_and_relabel(ws_labels, min_area_px=min_area_px)
        else:
            instance_mask = np.zeros(image.shape, dtype=np.int32)
    else:
        instance_mask = np.zeros(image.shape, dtype=np.int32)

    # Step E: Quantitative measurement on unsmoothed background-subtracted image.
    measurements_df = _measure_instances(instance_mask, bg_subtracted)

    params: dict[str, Any] = {
        "smooth_sigma": smooth_sigma,
        "bg_radius": bg_radius,
        "min_distance": min_distance,
        "min_area_px": min_area_px,
        "threshold_method": method_norm,
        "threshold": threshold,
    }
    return SegmentationResult(
        instance_mask=instance_mask,
        measurements_df=measurements_df,
        bg_subtracted=bg_subtracted,
        binary_mask=binary_mask,
        params=params,
    )


def _colorize_labels(instance_mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Assign each positive instance ID a vivid RGB color on a black background."""
    from matplotlib.colors import hsv_to_rgb

    h, w = instance_mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    n_labels = int(instance_mask.max())
    if n_labels == 0:
        return rgb

    rng = np.random.default_rng(seed)
    hues = np.linspace(0.0, 1.0, n_labels, endpoint=False)
    rng.shuffle(hues)
    sats = rng.uniform(0.70, 0.95, size=n_labels)
    vals = rng.uniform(0.80, 1.00, size=n_labels)
    palette = hsv_to_rgb(np.stack([hues, sats, vals], axis=-1))

    fg = instance_mask > 0
    rgb[fg] = palette[instance_mask[fg] - 1]
    return rgb


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.generator import apply_microscopy_physics, generate_clean_scene

    scene_seed = 42
    n_cells = 30
    psf_sigma = 1.3
    bg_level = 25.0
    read_noise = 4.0

    # Four representative SNR tiers: High (~15-20), Medium (~6-8), Low (~3-4), Very Low (~1.5-2).
    snr_tiers: list[tuple[str, float]] = [
        ("High SNR", 350.0),
        ("Medium SNR", 120.0),
        ("Low SNR", 55.0),
        ("Very Low SNR", 25.0),
    ]

    scene_rng = np.random.default_rng(scene_seed)
    clean_signal, gt_mask, gt_df = generate_clean_scene(
        shape=(256, 256),
        n_cells=n_cells,
        rng=scene_rng,
    )
    true_count = len(gt_df)
    gt_rgb = _colorize_labels(gt_mask, seed=scene_seed)

    fig, axes = plt.subplots(4, 4, figsize=(14.5, 14.2), constrained_layout=True)
    summary_rows: list[dict[str, Any]] = []

    for row_idx, (tier_name, budget) in enumerate(snr_tiers):
        noise_rng = np.random.default_rng(scene_seed + 200 + row_idx)
        noisy_img, snr = apply_microscopy_physics(
            clean_signal=clean_signal,
            instance_mask=gt_mask,
            photon_budget=budget,
            psf_sigma=psf_sigma,
            bg_level=bg_level,
            read_noise=read_noise,
            rng=noise_rng,
        )
        result = segment_classical(noisy_img)
        pred_count = len(result.measurements_df)
        count_error = pred_count - true_count
        pred_rgb = _colorize_labels(result.instance_mask, seed=scene_seed + 10 + row_idx)

        summary_rows.append(
            {
                "photon_budget": budget,
                "SNR": round(snr, 2),
                "true_count": true_count,
                "pred_count": pred_count,
                "count_error": count_error,
            }
        )

        ax_in, ax_gt, ax_bin, ax_pred = axes[row_idx]

        vmin, vmax = np.percentile(noisy_img, (0.5, 99.8))
        ax_in.imshow(noisy_img, cmap="gray", vmin=vmin, vmax=vmax)
        ax_in.set_title(f"{tier_name} | SNR = {snr:.2f} (B={budget:.0f})", fontsize=10)

        ax_gt.imshow(gt_rgb)
        ax_gt.set_title(f"Ground Truth Mask (N={true_count})", fontsize=10)

        ax_bin.imshow(result.binary_mask, cmap="gray", vmin=0, vmax=1)
        ax_bin.set_title("Binary Mask (Pre-Watershed)", fontsize=10)

        ax_pred.imshow(pred_rgb)
        ax_pred.set_title(f"Detected: {pred_count} / True: {true_count}", fontsize=10)

        for ax in (ax_in, ax_gt, ax_bin, ax_pred):
            ax.axis("off")

    fig.suptitle(
        f"Classical Rolling-Ball + Li Watershed Preview (seed={scene_seed}, N={true_count})",
        fontsize=13,
        fontweight="bold",
    )

    out_path = Path(__file__).resolve().parent.parent / "results" / "day2_classical_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    print(f"\nSaved preview figure to {out_path}")
