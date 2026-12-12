"""Pretrained Cellpose deep learning baseline wrapper for fluorescence microscopy."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.classical import (
    SegmentationResult,
    _filter_and_relabel,
    _measure_instances,
    subtract_background,
)


def load_cellpose_model(use_gpu: bool = True) -> Any:
    """Lazy-load and instantiate a pretrained Cellpose model (Cellpose 4.x compatible)."""
    from cellpose import models

    return models.CellposeModel(gpu=use_gpu)


def segment_cellpose(
    image: np.ndarray,
    model: Any,
    diameter: float | None = None,
    bg_radius: int = 30,
    min_area_px: int = 25,
) -> SegmentationResult:
    """Segment fluorescence cells with Cellpose and quantify intensity identically to classical."""
    out = model.eval(
        image.astype(np.float32),
        diameter=diameter,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
    )
    raw_mask = np.asarray(out[0], dtype=np.int32)
    instance_mask = _filter_and_relabel(raw_mask, min_area_px=min_area_px)

    bg_subtracted, _ = subtract_background(image, bg_radius=bg_radius)
    measurements_df = _measure_instances(instance_mask, bg_subtracted)

    params: dict[str, Any] = {
        "method": "cellpose",
        "diameter": diameter,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "bg_radius": bg_radius,
        "min_area_px": min_area_px,
    }
    return SegmentationResult(
        instance_mask=instance_mask,
        measurements_df=measurements_df,
        bg_subtracted=bg_subtracted,
        binary_mask=instance_mask > 0,
        params=params,
    )
