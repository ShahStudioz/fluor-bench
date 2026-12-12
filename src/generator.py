"""Synthetic fluorescence microscopy image generator with realistic optical physics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter

_CROSS_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class SyntheticSample:
    """Output bundle for a generated synthetic fluorescence microscopy frame."""

    image: np.ndarray
    clean_signal: np.ndarray
    instance_mask: np.ndarray
    ground_truth_df: pd.DataFrame
    empirical_snr: float
    params: dict[str, Any]


@dataclass
class _CellSpec:
    """Internal geometric and photometric specification for a single cell."""

    cy: float
    cx: float
    r_major: float
    r_minor: float
    theta: float
    peak_intensity: float
    gamma: float
    harmonics_amp: np.ndarray
    harmonics_phase: np.ndarray


def _sample_cell_spec(
    rng: np.random.Generator,
    cy: float,
    cx: float,
    radius_range: tuple[float, float],
) -> _CellSpec:
    r_min, r_max = radius_range
    r_major = float(rng.uniform(r_min, r_max))
    aspect = float(rng.uniform(0.65, 1.0))
    r_minor = float(np.clip(r_major * aspect, r_min, r_max))
    theta = float(rng.uniform(0.0, np.pi))
    peak_intensity = float(rng.uniform(0.35, 1.25))
    gamma = float(rng.uniform(0.55, 0.85))
    harmonics_amp = rng.uniform(-0.06, 0.06, size=3)
    harmonics_phase = rng.uniform(0.0, 2.0 * np.pi, size=3)
    return _CellSpec(
        cy=cy,
        cx=cx,
        r_major=r_major,
        r_minor=r_minor,
        theta=theta,
        peak_intensity=peak_intensity,
        gamma=gamma,
        harmonics_amp=harmonics_amp,
        harmonics_phase=harmonics_phase,
    )


def _contour_scale(
    phi: np.ndarray | float,
    harmonics_amp: np.ndarray,
    harmonics_phase: np.ndarray,
) -> np.ndarray | float:
    scale: np.ndarray | float = 1.0
    for idx, k in enumerate((2, 3, 4)):
        scale = scale + harmonics_amp[idx] * np.cos(k * phi + harmonics_phase[idx])
    return np.clip(scale, 0.80, 1.20)


def _boundary_distance_along(cell: _CellSpec, world_angle: float) -> float:
    """Exact distance from cell center to its boundary along `world_angle`."""
    psi = world_angle - cell.theta
    cos_p = np.cos(psi)
    sin_p = np.sin(psi)
    phi_local = float(np.arctan2(sin_p / cell.r_minor, cos_p / cell.r_major))
    scale = float(_contour_scale(phi_local, cell.harmonics_amp, cell.harmonics_phase))
    denom = float(np.hypot(cos_p / cell.r_major, sin_p / cell.r_minor))
    return scale / denom


def _rasterize_cell(
    cell: _CellSpec,
    shape: tuple[int, int],
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize a cell inside its tight bounding box.

    Returns:
        bbox: (y_slice, x_slice) within the canvas.
        mask: boolean array of pixels inside the cell.
        rho: normalized radial coordinate (<= 1 inside mask).
        intensity: smooth dome fluorescence intensity inside the cell.
    """
    h, w = shape
    max_r = int(np.ceil(cell.r_major * 1.25)) + 2
    y0 = max(0, int(np.floor(cell.cy)) - max_r)
    y1 = min(h, int(np.ceil(cell.cy)) + max_r + 1)
    x0 = max(0, int(np.floor(cell.cx)) - max_r)
    x1 = min(w, int(np.ceil(cell.cx)) + max_r + 1)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy = yy - cell.cy
    dx = xx - cell.cx

    cos_t = np.cos(cell.theta)
    sin_t = np.sin(cell.theta)
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t

    u_scaled = u / cell.r_major
    v_scaled = v / cell.r_minor
    r_norm = np.hypot(u_scaled, v_scaled)
    phi = np.arctan2(v_scaled, u_scaled)
    contour = _contour_scale(phi, cell.harmonics_amp, cell.harmonics_phase)
    rho = r_norm / contour

    mask = rho <= 1.0
    profile = np.zeros_like(rho, dtype=np.float64)
    profile[mask] = np.power(np.clip(1.0 - rho[mask] ** 2, 0.0, 1.0), cell.gamma)
    intensity = cell.peak_intensity * profile
    return (slice(y0, y1), slice(x0, x1)), mask, rho, intensity


def _fits_inside_canvas(cell: _CellSpec, shape: tuple[int, int], margin: int = 2) -> bool:
    h, w = shape
    pad = cell.r_major * 1.22 + margin
    return (pad <= cell.cy <= h - 1 - pad) and (pad <= cell.cx <= w - 1 - pad)


def _dilate_by_radius(mask: np.ndarray, gap: int) -> np.ndarray:
    if gap <= 0:
        return mask
    y, x = np.ogrid[-gap : gap + 1, -gap : gap + 1]
    disk = (x * x + y * y) <= gap * gap
    return binary_dilation(mask, structure=disk)


def count_touching_cells(instance_mask: np.ndarray) -> int:
    """Count how many cells share a 4-connected boundary with at least one other cell."""
    touching_ids: set[int] = set()
    for a, b in (
        (instance_mask[:-1, :], instance_mask[1:, :]),
        (instance_mask[:, :-1], instance_mask[:, 1:]),
    ):
        diff = (a > 0) & (b > 0) & (a != b)
        if np.any(diff):
            touching_ids.update(np.unique(a[diff]).tolist())
            touching_ids.update(np.unique(b[diff]).tolist())
    return len(touching_ids)


def generate_clean_scene(
    shape: tuple[int, int] = (256, 256),
    n_cells: int | None = None,
    touching_fraction: float = 0.30,
    radius_range: tuple[float, float] = (6.0, 14.0),
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate a noise-free synthetic fluorescence cell field and instance ground truth.

    Places elliptical, slightly irregular cells with smooth dome-like intensity profiles.
    A controlled fraction (~25-35% by default) are positioned as kissing pairs/triples to
    benchmark cell-splitting algorithms, while preventing heavy overlap or swallowing.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if n_cells is None:
        n_cells = int(rng.integers(25, 41))

    h, w = shape
    clean_signal = np.zeros((h, w), dtype=np.float64)
    instance_mask = np.zeros((h, w), dtype=np.int32)
    best_rho = np.full((h, w), np.inf, dtype=np.float64)

    # Plan touching group sizes (pairs and at most one triple) plus isolated singletons.
    target_touching = int(round(n_cells * touching_fraction))
    target_touching = min(max(target_touching, 0), n_cells)
    if target_touching == 1:
        target_touching = 2 if n_cells >= 2 else 0

    group_sizes: list[int] = []
    if target_touching >= 2:
        if target_touching % 2 == 1 and target_touching >= 3:
            group_sizes.append(3)
            target_touching -= 3
        group_sizes.extend([2] * (target_touching // 2))
    n_isolated = n_cells - sum(group_sizes)
    group_sizes.extend([1] * n_isolated)

    isolation_gap = 4
    max_overlap_ratio = 0.08
    border_margin = 2

    placed_cells: list[tuple[int, _CellSpec]] = []
    next_id = 1

    def _commit_cell(
        cell_id: int,
        bbox: tuple[slice, slice],
        mask: np.ndarray,
        rho: np.ndarray,
        intensity: np.ndarray,
    ) -> None:
        y_sl, x_sl = bbox
        local_best = best_rho[y_sl, x_sl]
        claim = mask & (rho < local_best)
        instance_mask[y_sl, x_sl][claim] = cell_id
        local_best[claim] = rho[claim]
        clean_signal[y_sl, x_sl][mask] += intensity[mask]

    def _place_anchor(gap: int) -> tuple[int, _CellSpec] | None:
        nonlocal next_id
        occupied_dilated = _dilate_by_radius(instance_mask > 0, gap)
        for _ in range(300):
            spec = _sample_cell_spec(rng, 0.0, 0.0, radius_range)
            pad = spec.r_major * 1.22 + border_margin
            if pad >= min(h, w) / 2.0:
                continue
            spec.cy = float(rng.uniform(pad, h - 1 - pad))
            spec.cx = float(rng.uniform(pad, w - 1 - pad))
            bbox, mask, rho, intensity = _rasterize_cell(spec, shape)
            if mask.sum() == 0:
                continue
            if np.any(occupied_dilated[bbox] & mask):
                continue
            cid = next_id
            next_id += 1
            _commit_cell(cid, bbox, mask, rho, intensity)
            placed_cells.append((cid, spec))
            return cid, spec
        return None

    def _place_kissing_partner(
        anchor_id: int,
        anchor: _CellSpec,
        group_ids: set[int],
        gap: int,
    ) -> tuple[int, _CellSpec] | None:
        nonlocal next_id
        anchor_mask = instance_mask == anchor_id
        anchor_area = int(anchor_mask.sum())
        other_mask = (instance_mask > 0) & (~np.isin(instance_mask, list(group_ids)))
        other_dilated = _dilate_by_radius(other_mask, gap)
        group_mask = np.isin(instance_mask, list(group_ids))

        for _ in range(250):
            partner = _sample_cell_spec(rng, 0.0, 0.0, radius_range)
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            d_anchor = _boundary_distance_along(anchor, angle)
            d_partner = _boundary_distance_along(partner, angle + np.pi)
            # Tiny overlap (0.4-1.4 px) yields reliable 4-connected kissing borders.
            kiss_overlap = float(rng.uniform(0.4, 1.4))
            dist = d_anchor + d_partner - kiss_overlap

            partner.cy = anchor.cy + dist * float(np.sin(angle))
            partner.cx = anchor.cx + dist * float(np.cos(angle))
            if not _fits_inside_canvas(partner, shape, margin=border_margin):
                continue

            bbox, mask, rho, intensity = _rasterize_cell(partner, shape)
            partner_area = int(mask.sum())
            if partner_area == 0:
                continue

            # Stay well clear of cells outside this touching group.
            if np.any(other_dilated[bbox] & mask):
                continue

            # Verify contact with anchor and strictly bounded overlap with group members.
            local_anchor = anchor_mask[bbox]
            local_group = group_mask[bbox]
            overlap_group = int((local_group & mask).sum())
            if overlap_group > max_overlap_ratio * min(anchor_area, partner_area):
                continue

            dilated_partner = binary_dilation(mask, structure=_CROSS_4)
            if not np.any(dilated_partner & local_anchor):
                continue

            # Ensure neither cell is swallowed after Voronoi (min-rho) ownership split.
            local_best = best_rho[bbox]
            claimed = mask & (rho < local_best)
            if int(claimed.sum()) < int(0.90 * partner_area):
                continue

            cid = next_id
            next_id += 1
            _commit_cell(cid, bbox, mask, rho, intensity)
            placed_cells.append((cid, partner))
            return cid, partner
        return None

    for g_size in group_sizes:
        anchor_placed = _place_anchor(gap=isolation_gap)
        if anchor_placed is None:
            # Relax gap slightly if canvas is densely packed.
            anchor_placed = _place_anchor(gap=2)
        if anchor_placed is None:
            continue

        anchor_id, anchor_spec = anchor_placed
        group_ids = {anchor_id}
        for _ in range(g_size - 1):
            partner_placed = _place_kissing_partner(
                anchor_id=anchor_id,
                anchor=anchor_spec,
                group_ids=group_ids,
                gap=isolation_gap,
            )
            if partner_placed is None:
                # Fallback to placing as an isolated cell so total cell count stays close.
                fallback = _place_anchor(gap=2)
                if fallback is not None:
                    group_ids.add(fallback[0])
            else:
                group_ids.add(partner_placed[0])

    # Build ground-truth table directly from final instance_mask and clean_signal.
    rows: list[dict[str, Any]] = []
    for cid in range(1, next_id):
        ys, xs = np.nonzero(instance_mask == cid)
        if ys.size == 0:
            continue
        area_px = int(ys.size)
        integrated = float(clean_signal[ys, xs].sum())
        rows.append(
            {
                "cell_id": int(cid),
                "centroid_y": float(ys.mean()),
                "centroid_x": float(xs.mean()),
                "area_px": area_px,
                "integrated_intensity": integrated,
                "mean_intensity": integrated / area_px,
            }
        )

    ground_truth_df = pd.DataFrame(
        rows,
        columns=[
            "cell_id",
            "centroid_y",
            "centroid_x",
            "area_px",
            "integrated_intensity",
            "mean_intensity",
        ],
    )
    return clean_signal.astype(np.float32), instance_mask, ground_truth_df


def _generate_uneven_background(
    shape: tuple[int, int],
    bg_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a gentle 2D low-frequency illumination gradient / vignetting field."""
    if bg_level <= 0.0:
        return np.zeros(shape, dtype=np.float64)

    h, w = shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h),
        np.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    cy = float(rng.uniform(-0.45, 0.45))
    cx = float(rng.uniform(-0.45, 0.45))
    sigma_vig = float(rng.uniform(1.6, 2.4))
    tilt_y = float(rng.uniform(-0.06, 0.06))
    tilt_x = float(rng.uniform(-0.06, 0.06))

    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    field = np.exp(-r2 / (2.0 * sigma_vig**2)) + tilt_y * yy + tilt_x * xx
    field = np.clip(field, 0.1, None)
    field *= bg_level / float(field.mean())
    return field


def apply_microscopy_physics(
    clean_signal: np.ndarray,
    instance_mask: np.ndarray,
    photon_budget: float,
    psf_sigma: float = 1.3,
    bg_level: float = 25.0,
    read_noise: float = 4.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Apply diffraction blur, uneven background, and Poisson-Gaussian camera noise.

    Returns:
        image: degraded float32 microscopy frame (clipped at >= 0).
        empirical_snr: measured (mean_cell_intensity - mean_bg) / std_bg.
    """
    if rng is None:
        rng = np.random.default_rng()

    signal_f64 = clean_signal.astype(np.float64)
    blurred_signal = (
        gaussian_filter(signal_f64, sigma=psf_sigma) if psf_sigma > 0.0 else signal_f64
    )
    background = _generate_uneven_background(clean_signal.shape, bg_level, rng)

    expected_photons = np.clip(blurred_signal * photon_budget + background, 0.0, None)
    shot_noisy = rng.poisson(expected_photons).astype(np.float64)
    readout_noisy = shot_noisy + rng.normal(0.0, read_noise, size=clean_signal.shape)
    image = np.clip(readout_noisy, 0.0, None).astype(np.float32)

    fg_pixels = image[instance_mask > 0]
    bg_pixels = image[instance_mask == 0]
    mean_fg = float(fg_pixels.mean()) if fg_pixels.size > 0 else 0.0
    mean_bg = float(bg_pixels.mean()) if bg_pixels.size > 0 else 0.0
    std_bg = float(bg_pixels.std()) if bg_pixels.size > 0 else 0.0
    empirical_snr = (mean_fg - mean_bg) / std_bg if std_bg > 0.0 else 0.0

    return image, empirical_snr


def generate_synthetic_sample(
    seed: int = 42,
    shape: tuple[int, int] = (256, 256),
    n_cells: int | None = None,
    photon_budget: float = 150.0,
    psf_sigma: float = 1.3,
    bg_level: float = 25.0,
    read_noise: float = 4.0,
    touching_fraction: float = 0.30,
    radius_range: tuple[float, float] = (6.0, 14.0),
) -> SyntheticSample:
    """Generate a complete synthetic microscopy sample (clean ground truth + noisy image)."""
    rng = np.random.default_rng(seed)
    clean_signal, instance_mask, ground_truth_df = generate_clean_scene(
        shape=shape,
        n_cells=n_cells,
        touching_fraction=touching_fraction,
        radius_range=radius_range,
        rng=rng,
    )
    image, empirical_snr = apply_microscopy_physics(
        clean_signal=clean_signal,
        instance_mask=instance_mask,
        photon_budget=photon_budget,
        psf_sigma=psf_sigma,
        bg_level=bg_level,
        read_noise=read_noise,
        rng=rng,
    )
    n_generated = len(ground_truth_df)
    n_touching = count_touching_cells(instance_mask)
    params: dict[str, Any] = {
        "seed": seed,
        "shape": shape,
        "n_cells_requested": n_cells,
        "n_cells_generated": n_generated,
        "touching_cells": n_touching,
        "touching_fraction_actual": n_touching / n_generated if n_generated > 0 else 0.0,
        "photon_budget": photon_budget,
        "psf_sigma": psf_sigma,
        "bg_level": bg_level,
        "read_noise": read_noise,
        "radius_range": radius_range,
    }
    return SyntheticSample(
        image=image,
        clean_signal=clean_signal,
        instance_mask=instance_mask,
        ground_truth_df=ground_truth_df,
        empirical_snr=empirical_snr,
        params=params,
    )


def _colorize_instance_mask(instance_mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Map each cell ID to a distinct vivid RGB color on a black background."""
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

    scene_seed = 42
    n_cells = 30
    psf_sigma = 1.3
    bg_level = 25.0
    read_noise = 4.0
    photon_budgets = [350.0, 200.0, 120.0, 70.0, 40.0, 25.0]

    scene_rng = np.random.default_rng(scene_seed)
    clean_signal, instance_mask, gt_df = generate_clean_scene(
        shape=(256, 256),
        n_cells=n_cells,
        rng=scene_rng,
    )
    clean_blurred = gaussian_filter(clean_signal.astype(np.float64), sigma=psf_sigma)
    mask_rgb = _colorize_instance_mask(instance_mask, seed=scene_seed)

    n_touch = count_touching_cells(instance_mask)
    print(
        f"Generated clean scene: {len(gt_df)} cells "
        f"({n_touch}/{len(gt_df)} touching = {100.0 * n_touch / len(gt_df):.1f}%)\n"
    )
    print("First 5 rows of ground_truth_df:")
    print(gt_df.head(5).to_string(index=False))
    print("\nMeasured SNR across photon budgets:")

    noisy_frames: list[tuple[float, np.ndarray, float]] = []
    for idx, budget in enumerate(photon_budgets):
        noise_rng = np.random.default_rng(scene_seed + 100 + idx)
        img, snr = apply_microscopy_physics(
            clean_signal=clean_signal,
            instance_mask=instance_mask,
            photon_budget=budget,
            psf_sigma=psf_sigma,
            bg_level=bg_level,
            read_noise=read_noise,
            rng=noise_rng,
        )
        noisy_frames.append((budget, img, snr))
        print(f"  photon_budget = {budget:6.1f} -> empirical SNR = {snr:5.2f}")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), constrained_layout=True)
    ax_flat = axes.ravel()

    ax_flat[0].imshow(clean_blurred, cmap="gray", vmin=0.0, vmax=np.percentile(clean_blurred, 99.9))
    ax_flat[0].set_title(f"Clean Blurred (PSF σ={psf_sigma})")
    ax_flat[0].axis("off")

    ax_flat[1].imshow(mask_rgb)
    ax_flat[1].set_title(f"Ground Truth Mask (N={len(gt_df)}, {n_touch} touching)")
    ax_flat[1].axis("off")

    for ax, (budget, img, snr) in zip(ax_flat[2:], noisy_frames):
        vmin, vmax = np.percentile(img, (0.5, 99.8))
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"Budget={budget:.0f} | SNR={snr:.2f}")
        ax.axis("off")

    fig.suptitle(
        f"Synthetic Fluorescence Microscopy Preview (seed={scene_seed}, 256×256)",
        fontsize=13,
        fontweight="bold",
    )

    out_path = Path(__file__).resolve().parent.parent / "results" / "day1_synthetic_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved preview figure to {out_path}")
