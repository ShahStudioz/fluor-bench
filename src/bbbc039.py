"""Loader and ground-truth decoder for the BBBC039 Hoechst U2OS nuclei benchmark."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from skimage.io import imread
from skimage.measure import label as sk_label

from src.classical import _measure_instances

BBBC039_IMAGES_URL = "https://data.broadinstitute.org/bbbc/BBBC039/images.zip"
BBBC039_MASKS_URL = "https://data.broadinstitute.org/bbbc/BBBC039/masks.zip"


def _iter_valid_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """Return sorted non-hidden files under `root` matching any suffix (case-insensitive)."""
    if not root.exists():
        return []
    suffixes_lower = tuple(s.lower() for s in suffixes)
    matches = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in suffixes_lower
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    ]
    return sorted(matches)


def _download_and_extract_zip(url: str, dest_dir: Path, subdir_name: str) -> None:
    """Download a zip archive from `url` and safely extract its files into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{subdir_name}.zip"

    try:
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and "__MACOSX" not in Path(info.filename).parts
                and not Path(info.filename).name.startswith("._")
            ]
            has_prefix = bool(members) and all(
                Path(m.filename).parts[0] == subdir_name for m in members
            )
            extract_root = (dest_dir if has_prefix else dest_dir / subdir_name).resolve()
            extract_root.mkdir(parents=True, exist_ok=True)

            for info in members:
                target = (extract_root / info.filename).resolve()
                if not target.is_relative_to(extract_root):
                    raise ValueError(f"Unsafe zip member path: {info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    finally:
        if zip_path.exists():
            zip_path.unlink()


def download_bbbc039(data_dir: str | Path = "data/bbbc039") -> Path:
    """Download and extract BBBC039 fluorescence images and masks if not already present."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if not _iter_valid_files(root, (".tif", ".tiff")):
        _download_and_extract_zip(BBBC039_IMAGES_URL, root, "images")
    if not _iter_valid_files(root, (".png",)):
        _download_and_extract_zip(BBBC039_MASKS_URL, root, "masks")

    return root


def decode_bbbc039_mask(mask_path: Path | str) -> np.ndarray:
    """Decode a BBBC039 PNG mask into a sequential int32 instance mask (0=bg, 1..N=nuclei)."""
    raw = imread(str(mask_path))
    channel0 = raw[:, :, 0] if raw.ndim == 3 else raw
    return sk_label(channel0, background=0).astype(np.int32)


def load_bbbc039_subset(
    data_dir: str | Path = "data/bbbc039",
    n_samples: int = 20,
) -> list[dict[str, Any]]:
    """Load an evenly spaced deterministic subset of paired BBBC039 images and ground truth.

    Returns:
        List of dicts with keys: `name`, `image` (float32), `gt_mask` (int32), `gt_df`.
    """
    root = Path(data_dir)
    image_map = {p.stem: p for p in _iter_valid_files(root, (".tif", ".tiff"))}
    mask_map = {p.stem: p for p in _iter_valid_files(root, (".png",))}
    matched_stems = sorted(image_map.keys() & mask_map.keys())

    if not matched_stems:
        raise FileNotFoundError(
            f"No paired BBBC039 .tif/.png files found under {root}. "
            "Call download_bbbc039() first."
        )

    n_select = min(max(n_samples, 0), len(matched_stems))
    if n_select == 0:
        return []

    indices = np.linspace(0, len(matched_stems) - 1, num=n_select, dtype=int)
    selected_stems = [matched_stems[int(idx)] for idx in indices]

    samples: list[dict[str, Any]] = []
    for stem in selected_stems:
        raw_img = np.squeeze(imread(str(image_map[stem])))
        if raw_img.ndim == 3:
            raw_img = raw_img[:, :, 0]
        image = raw_img.astype(np.float32)

        gt_mask = decode_bbbc039_mask(mask_map[stem])
        gt_df = _measure_instances(gt_mask, image)
        samples.append(
            {
                "name": stem,
                "image": image,
                "gt_mask": gt_mask,
                "gt_df": gt_df,
            }
        )

    return samples
