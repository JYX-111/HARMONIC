"""Compute twelve interpretable cell descriptors from an instance mask."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from skimage.measure import regionprops


def _safe_float(x: Any, default: float | None = 0.0) -> float | None:
    if x is None:
        return default
    value = float(x)
    return value if np.isfinite(value) else default


def _bbox_area_from_bbox(bbox: Sequence[int]) -> float:
    # bbox = (min_row, min_col, max_row, max_col)
    r0, c0, r1, c1 = bbox
    return float(max(0, r1 - r0) * max(0, c1 - c0))


def _equiv_diameter_from_area(a: float) -> float:
    # diameter of circle with same area
    a = max(0.0, float(a))
    return float(2.0 * np.sqrt(a / (np.pi + 1e-12)))


def _zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    return (x - mu) / (sd + eps)


def compute_cell_morph_features(
    mask: np.ndarray,
    cell_ids: Sequence[int] | Sequence[str],
    *,
    standardize: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """
    Args:
      mask: [H,W] instance labels (0 background)
      cell_ids: positive integer mask labels in expression row order
      standardize: if True, log1p size-like features then z-score across cells

    Returns:
      feat_np: [N,K] float32
      names: list of feature names (length K)
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D [H,W], got shape={mask.shape}")

    ids = [int(label) for label in cell_ids]

    N = len(ids)

    m = np.asarray(mask)
    if m.dtype.kind == "f" and np.isfinite(m).all() and (m == np.floor(m)).all():
        m = m.astype(np.int64)
    if m.dtype.kind not in "iu" or m.min() < 0:
        raise ValueError("The instance mask must contain nonnegative integer labels.")

    # regionprops allocates by maximum label. Dense temporary labels avoid
    # large allocations for specimens with sparse, globally assigned IDs.
    if int(m.max()) > max(65536, 4 * N):
        labels = np.unique(m)
        labels = labels[labels > 0]
        dense = np.zeros(m.shape, dtype=np.int32)
        for start in range(0, len(m), 512):
            block = m[start : start + 512]
            dense[start : start + 512] = np.searchsorted(labels, block, side="right")
        prop_map = {int(labels[p.label - 1]): p for p in regionprops(dense)}
    else:
        prop_map = {int(p.label): p for p in regionprops(m)}

    names = [
        "area",
        "bbox_area",
        "convex_area",
        "eccentricity",
        "equivalent_diameter",
        "extent",
        "major_axis_length",
        "minor_axis_length",
        "orientation",
        "perimeter",
        "solidity",
        "hw_ratios",
    ]
    K = len(names)
    feat = np.zeros((N, K), dtype=np.float32)

    for i, cid in enumerate(ids):
        if cid not in prop_map:
            raise ValueError(
                f"Instance label {cid} is absent from the mask. Check adata.obs['mask_id'] "
                "and use an instance mask with a distinct label for each cell."
            )
        p = prop_map[cid]

        area = _safe_float(getattr(p, "area", 0.0), 0.0)
        bbox_area = _safe_float(getattr(p, "area_bbox", None), None)
        if bbox_area is None:
            bbox_area = _bbox_area_from_bbox(getattr(p, "bbox", (0, 0, 0, 0)))
        convex_area = _safe_float(getattr(p, "area_convex", None), None)
        if convex_area is None:
            convex_area = float(np.sum(p.convex_image))

        eccentricity = _safe_float(getattr(p, "eccentricity", 0.0), 0.0)
        equiv_d = _safe_float(getattr(p, "equivalent_diameter_area", None), None)
        if equiv_d is None:
            equiv_d = _equiv_diameter_from_area(area)

        extent = _safe_float(getattr(p, "extent", 0.0), 0.0)
        major = _safe_float(p.axis_major_length, 0.0)
        minor = _safe_float(p.axis_minor_length, 0.0)
        orientation = _safe_float(getattr(p, "orientation", 0.0), 0.0)
        perimeter = _safe_float(getattr(p, "perimeter", 0.0), 0.0)
        solidity = _safe_float(getattr(p, "solidity", 0.0), 0.0)
        hw = float(major / (minor + 1e-6))

        feat[i, :] = np.array(
            [
                area,
                bbox_area,
                convex_area,
                eccentricity,
                equiv_d,
                extent,
                major,
                minor,
                orientation,
                perimeter,
                solidity,
                hw,
            ],
            dtype=np.float32,
        )

    if standardize:
        # log1p for size-like features to reduce heavy-tailed scale
        # (area / bbox_area / convex_area / diameter / major/minor/perimeter)
        size_idx = [0, 1, 2, 4, 6, 7, 9]
        feat2 = feat.copy()
        feat2[:, size_idx] = np.log1p(np.clip(feat2[:, size_idx], a_min=0.0, a_max=None))
        feat2 = _zscore(feat2)
        feat = feat2.astype(np.float32, copy=False)

    return feat.astype(np.float32, copy=False), names
