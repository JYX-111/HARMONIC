"""Load cell profiles and registered histology and construct directed LR graphs.

Place the shared lr_pairs.csv in the dataset root. Each sample subdirectory
contains an AnnData file and HE.npy, with instance labels in
adata.uns["instance_mask"] or mask.npy. The loader also accepts paired legacy
expression and metadata tables when the sample has no .h5ad file.

Edge attributes are pixel distance, ligand-receptor coexpression and the LR
pair index, in that order.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .histology import validate_rgb


@dataclass
class _Cells:
    expression: np.ndarray
    genes: list[str]
    coordinates: np.ndarray
    cell_ids: list[str]
    mask_ids: list[int]
    cell_types: list[str] | None
    instance_mask: np.ndarray | None = None
    normalized_expression: np.ndarray | None = None


def _instance_ids(labels) -> list[int]:
    """Resolve numeric instance labels without changing the original barcodes."""
    try:
        ids = pd.Index(pd.to_numeric(labels, errors="raise")).astype("Int64")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "Cell barcodes require positive integer instance labels in adata.obs['mask_id']."
        ) from error
    if ids.hasnans or not ids.is_unique or (ids <= 0).any():
        raise ValueError("mask_id values must be unique positive integers within each slice.")
    return ids.to_numpy(dtype=np.int64).tolist()


def _read_h5ad(path: Path) -> _Cells:
    """Use AnnData's row order for all cell attributes and retain original IDs."""
    adata = ad.read_h5ad(path)
    if adata.X is None or not adata.n_obs or not adata.n_vars:
        raise ValueError(f"Expected a nonempty cell-by-gene matrix in {path}.")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError(f"AnnData obs_names and var_names must each be unique in {path}.")
    if "spatial" not in adata.obsm:
        raise ValueError(f"Missing adata.obsm['spatial'] in {path}.")
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    if coords.shape != (adata.n_obs, 2):
        raise ValueError("adata.obsm['spatial'] must contain two pixel coordinates (x, y) per cell.")

    cell_ids = adata.obs_names.astype(str).tolist()
    mask_ids = _instance_ids(adata.obs.get("mask_id", adata.obs_names))
    cell_types = None
    if "cell_type" in adata.obs:
        cell_types = adata.obs["cell_type"].astype("string").fillna("").tolist()
    # Quantile normalization requires a dense row. Cast before materializing
    # the matrix to avoid a second dense copy for integer-valued counts.
    matrix = adata.X.astype(np.float32, copy=False)
    if sparse.issparse(matrix):
        matrix = matrix.toarray()

    # Tied expression ranks can be ordered differently across NumPy builds.
    # Reuse the example's training transform only while its source matrix matches.
    normalized = None
    if "harmonic_log1p_quantile" in adata.layers:
        digest = hashlib.sha256(np.ascontiguousarray(matrix, dtype="<f4")).hexdigest()
        if digest == adata.uns.get("harmonic_X_sha256"):
            normalized = np.asarray(adata.layers["harmonic_log1p_quantile"], dtype=np.float32)
    return _Cells(
        matrix, adata.var_names.astype(str).tolist(), coords, cell_ids, mask_ids,
        cell_types, adata.uns.get("instance_mask"), normalized,
    )


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix} ({path})")


def _find_data_meta_tables(sample_dir: Path) -> tuple[Path, Path]:
    """Prefer the matching or only AnnData file before looking for legacy tables."""
    h5ad_files = sorted(sample_dir.glob("*.h5ad"))
    if h5ad_files:
        preferred = sample_dir / f"{sample_dir.name}.h5ad"
        if len(h5ad_files) > 1 and preferred not in h5ad_files:
            raise ValueError(
                f"Multiple .h5ad files found under {sample_dir}; name the intended "
                f"file {sample_dir.name}.h5ad or keep only one: {h5ad_files}"
            )
        h5ad_path = preferred if preferred in h5ad_files else h5ad_files[0]
        return h5ad_path, h5ad_path

    exts = [".csv", ".xlsx", ".xls"]

    data_map: dict[str, Path] = {}
    meta_map: dict[str, Path] = {}

    for ext in exts:
        # Ignore intermediate tables produced by optional virtual-cell aggregation.
        for p in sample_dir.glob(f"*{ext}"):
            if p.stem.startswith("virtual_cells_"):
                continue
            stem = p.stem  # filename without suffix
            if stem.endswith("_data"):
                pref = stem[: -len("_data")]
                if pref:
                    data_map[pref] = p
            elif stem.endswith("_meta"):
                pref = stem[: -len("_meta")]
                if pref:
                    meta_map[pref] = p

    common = sorted(set(data_map.keys()) & set(meta_map.keys()))
    if not common:
        raise FileNotFoundError(
            f"Cannot find a .h5ad file or matched <prefix>_data and <prefix>_meta "
            f"tables under {sample_dir}. "
            f"Supported: <prefix>_data(.csv|.xlsx|.xls) and <prefix>_meta(.csv|.xlsx|.xls). "
            f"Found data prefixes={sorted(data_map.keys())}, meta prefixes={sorted(meta_map.keys())}."
        )

    pref = common[0]
    return data_map[pref], meta_map[pref]


def _infer_id_col(df: pd.DataFrame) -> str | None:
    for c in ["ID", "id", "cell_id", "cellID", "barcode", "CellID", "CellId"]:
        if c in df.columns:
            return c
    return None


def _infer_cell_type_col(meta: pd.DataFrame) -> str | None:
    for c in ["cell_type", "celltype", "CellType", "cellType", "type", "Type"]:
        if c in meta.columns:
            return c
    if len(meta.columns) > 0:
        last = meta.columns[-1]
        if isinstance(last, str) and ("type" in last.lower()):
            return last
    return None


def _infer_coord_cols(meta: pd.DataFrame) -> tuple[str, str]:
    candidates = [
        ("x", "y"),
        ("X", "Y"),
        ("cx", "cy"),
        ("center_x", "center_y"),
        ("centroid_x", "centroid_y"),
        ("row", "col"),
        ("Row", "Col"),
        ("pos_x", "pos_y"),
        ("PosX", "PosY"),
    ]
    cols = set(meta.columns)
    for a, b in candidates:
        if a in cols and b in cols:
            return a, b

    raise ValueError(
        f"Cannot infer coordinate columns from meta columns: {list(meta.columns)}. "
        "Please rename your coordinate columns to X/Y or x/y."
    )


def _safe_str(x: Any) -> str:
    return "" if pd.isna(x) else str(x)


def _split_complex(g: str) -> list[str]:
    """Require all subunits in a complex separated by '&' or '_'."""
    g = _safe_str(g).strip()
    if not g:
        return []
    parts = []
    for chunk in g.replace("&", "_").split("_"):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts if parts else [g]


@dataclass(frozen=True)
class LRSpec:
    pair_id: int
    ligand_raw: str
    receptor_raw: str
    ligand_parts: tuple[str, ...]
    receptor_parts: tuple[str, ...]
    pathway: str = ""
    mechanism: str = ""


def _load_lr_pairs(lr_pairs_path: Path) -> list[LRSpec]:
    df = _read_table(lr_pairs_path)
    col_map = {str(c).lower(): c for c in df.columns}
    if "ligand" not in col_map or "receptor" not in col_map:
        raise ValueError(
            f"lr_pairs.csv must contain columns 'ligand' and 'receptor'. Got: {list(df.columns)}"
        )

    ligand_c = col_map["ligand"]
    receptor_c = col_map["receptor"]
    pathway_c = col_map.get("pathway", None)
    type_c = col_map.get("type", None)

    specs: list[LRSpec] = []
    for _, row in df.iterrows():
        lig = _safe_str(row[ligand_c]).strip()
        rec = _safe_str(row[receptor_c]).strip()
        if not lig or not rec:
            continue
        pathway = _safe_str(row[pathway_c]).strip() if pathway_c else ""
        mech = _safe_str(row[type_c]).strip() if type_c else ""
        lig_parts = tuple(_split_complex(lig))
        rec_parts = tuple(_split_complex(rec))
        specs.append(
            LRSpec(
                pair_id=len(specs),
                ligand_raw=lig,
                receptor_raw=rec,
                ligand_parts=lig_parts,
                receptor_parts=rec_parts,
                pathway=pathway,
                mechanism=mech,
            )
        )
    if len(specs) == 0:
        raise ValueError(f"No valid LR pairs found in {lr_pairs_path}")
    return specs


def _read_legacy(data_path: Path, meta_path: Path) -> _Cells:
    """Match legacy expression and metadata rows by numeric instance ID."""
    data = _read_table(data_path)
    meta = _read_table(meta_path)
    data = data.loc[:, ~data.columns.str.lower().str.startswith("unnamed")]
    meta = meta.loc[:, ~meta.columns.str.lower().str.startswith("unnamed")]
    data_id = _infer_id_col(data)
    meta_id = _infer_id_col(meta)
    if data_id is None or meta_id is None:
        raise ValueError("Legacy expression and metadata tables must each contain a cell ID column.")

    def index_cells(table, key):
        keep = table[key].astype(str).str.strip().str.lower() != "total"
        table = table.loc[keep].copy()
        table.index = _instance_ids(table.pop(key))
        return table

    data = index_cells(data, data_id)
    meta = index_cells(meta, meta_id)
    if data.empty or not data.index.isin(meta.index).all():
        raise ValueError("Every cell in the expression table must have matching metadata.")
    meta = meta.loc[data.index]
    coords = meta[list(_infer_coord_cols(meta))].to_numpy(dtype=np.float32)
    type_col = _infer_cell_type_col(meta)
    types = meta[type_col].astype("string").fillna("").tolist() if type_col else None
    return _Cells(
        data.to_numpy(dtype=np.float32),
        data.columns.tolist(),
        coords,
        data.index.astype(str).tolist(),
        data.index.tolist(),
        types,
    )


def _read_cells(data_path: Path, meta_path: Path) -> _Cells:
    cells = (
        _read_h5ad(data_path) if data_path.suffix.lower() == ".h5ad" else _read_legacy(data_path, meta_path)
    )
    if not np.isfinite(cells.coordinates).all():
        raise ValueError(f"Non-finite spatial coordinates in {meta_path}.")
    if not np.isfinite(cells.expression).all() or np.any(cells.expression < 0):
        raise ValueError(f"Expected finite, nonnegative, untransformed expression values in {data_path}.")
    return cells


def _build_active_mask(expr_log: np.ndarray, percentile: float) -> np.ndarray:
    """Use the within-cell expression percentile to identify active genes."""
    if not (0.0 < percentile < 100.0):
        raise ValueError(f"percentile must be (0,100), got {percentile}")
    thr = np.percentile(expr_log, percentile, axis=1, keepdims=True)  # [N,1]
    return expr_log >= thr


def _quantile_normalize_rows(x: np.ndarray) -> np.ndarray:
    """Align expression quantiles across cells."""
    if x.ndim != 2:
        raise ValueError(f"quantile_normalize expects 2D array, got shape={x.shape}")
    if x.size == 0:
        return x.astype(np.float32, copy=True)

    order = np.argsort(x, axis=1)
    sorted_x = np.take_along_axis(x, order, axis=1)
    mean_sorted = sorted_x.mean(axis=0)
    inv = np.argsort(order, axis=1)
    out = mean_sorted[inv]
    return out.astype(np.float32, copy=False)


def _compute_radius_neighbors(
    coords: np.ndarray, radius_px: float, include_self: bool = False
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Build a radius graph using cKDTree (ball query).
    Returns per-node neighbor indices and distances (in pixels).
    """
    if radius_px <= 0:
        raise ValueError(f"radius_px must be > 0, got {radius_px}")
    tree = cKDTree(coords)
    nbr_idx_list = tree.query_ball_point(coords, r=float(radius_px))
    out_idx: list[np.ndarray] = []
    out_dist: list[np.ndarray] = []
    for i, nbrs in enumerate(nbr_idx_list):
        if not include_self:
            nbrs = [j for j in nbrs if j != i]
        if len(nbrs) == 0:
            out_idx.append(np.zeros((0,), dtype=np.int64))
            out_dist.append(np.zeros((0,), dtype=np.float32))
            continue
        js = np.asarray(nbrs, dtype=np.int64)
        ds = np.linalg.norm(coords[js] - coords[i], axis=1).astype(np.float32)
        out_idx.append(js)
        out_dist.append(ds)
    return out_idx, out_dist


def _build_cross_slice_edges(
    sender_sample: dict[str, Any],
    receiver_sample: dict[str, Any],
    *,
    sender_offset: int,
    receiver_offset: int,
    neighborhood_px: float,
    interslice_px: float,
) -> tuple[list[int], list[int], list[int], list[float], list[float]]:
    """
    Build directed CCC edges from one slice to an adjacent slice.

    Distance is computed in 3D:
        d = sqrt(dx^2 + dy^2 + dz^2)
    where dz == interslice_px.
    """
    radius_px = float(neighborhood_px)
    dz = float(interslice_px)
    if radius_px <= 0:
        return [], [], [], [], []

    xy_max_sq = radius_px * radius_px - dz * dz
    if xy_max_sq <= 0:
        return [], [], [], [], []
    xy_max = math.sqrt(xy_max_sq)

    send_gene_names = [str(x) for x in sender_sample["gene_names"]]
    recv_gene_names = [str(x) for x in receiver_sample["gene_names"]]
    if send_gene_names != recv_gene_names:
        raise ValueError("3D mode currently requires adjacent slices to share the same gene order.")

    coords_s = sender_sample["coords"].detach().cpu().numpy().astype(np.float32)
    coords_r = receiver_sample["coords"].detach().cpu().numpy().astype(np.float32)
    expr_s = sender_sample["expr_log"].detach().cpu().numpy().astype(np.float32)
    expr_r = receiver_sample["expr_log"].detach().cpu().numpy().astype(np.float32)
    act_s = sender_sample["active_mask"].detach().cpu().numpy().astype(bool)
    act_r = receiver_sample["active_mask"].detach().cpu().numpy().astype(bool)

    gene_to_idx = {g: i for i, g in enumerate(send_gene_names)}
    pairs_kept = list(sender_sample["lr_pairs"]["pairs_kept"])

    simple_pairs = []
    complex_pairs = []
    for spec in pairs_kept:
        lig_parts = [str(x) for x in spec["ligand_parts"]]
        rec_parts = [str(x) for x in spec["receptor_parts"]]
        if any(g not in gene_to_idx for g in lig_parts) or any(g not in gene_to_idx for g in rec_parts):
            continue
        lig_idx = [gene_to_idx[g] for g in lig_parts]
        rec_idx = [gene_to_idx[g] for g in rec_parts]
        pid = int(spec["pair_id"])
        if len(lig_idx) == 1 and len(rec_idx) == 1:
            simple_pairs.append((pid, lig_idx[0], rec_idx[0]))
        else:
            complex_pairs.append((pid, lig_idx, rec_idx))

    tree = cKDTree(coords_s)
    nbr_idx_list = tree.query_ball_point(coords_r, r=xy_max)

    src_list: list[int] = []
    dst_list: list[int] = []
    lrid_list: list[int] = []
    dist_list: list[float] = []
    coexpr_list: list[float] = []

    if simple_pairs:
        pair_ids = np.array([p[0] for p in simple_pairs], dtype=np.int64)
        lig_idx = np.array([p[1] for p in simple_pairs], dtype=np.int64)
        rec_idx = np.array([p[2] for p in simple_pairs], dtype=np.int64)

    for rcv in range(coords_r.shape[0]):
        senders = np.asarray(nbr_idx_list[rcv], dtype=np.int64)
        if senders.size == 0:
            continue

        dx = coords_s[senders, 0] - coords_r[rcv, 0]
        dy = coords_s[senders, 1] - coords_r[rcv, 1]
        d3 = np.sqrt(dx * dx + dy * dy + dz * dz).astype(np.float32)
        keep_radius = d3 <= radius_px
        if not np.any(keep_radius):
            continue
        senders = senders[keep_radius]
        d3 = d3[keep_radius]
        if senders.size == 0:
            continue

        if simple_pairs:
            rec_active = act_r[rcv, rec_idx]
            rec_expr = expr_r[rcv, rec_idx]
            lig_active = act_s[senders][:, lig_idx]
            keep = lig_active & rec_active[None, :]

            s_slot, k_slot = np.nonzero(keep)
            if s_slot.size > 0:
                picked_s = senders[s_slot]
                picked_d = d3[s_slot]
                picked_pid = pair_ids[k_slot]
                lig_expr = expr_s[picked_s, lig_idx[k_slot]]
                rec_expr_p = rec_expr[k_slot]
                coexpr = lig_expr * rec_expr_p

                src_list.extend((picked_s + int(sender_offset)).tolist())
                dst_list.extend([int(receiver_offset) + rcv] * int(s_slot.size))
                dist_list.extend(picked_d.astype(float).tolist())
                coexpr_list.extend(coexpr.astype(float).tolist())
                lrid_list.extend(picked_pid.tolist())

        for pid, lig_comp, rec_comp in complex_pairs:
            if not bool(act_r[rcv, rec_comp].all()):
                continue
            send_ok = act_s[senders][:, lig_comp].all(axis=1)
            if not np.any(send_ok):
                continue
            ok_slots = np.nonzero(send_ok)[0]
            picked_s = senders[ok_slots]
            picked_d = d3[ok_slots]
            lig_expr = np.min(expr_s[picked_s][:, lig_comp], axis=1)
            rec_expr_c = float(np.min(expr_r[rcv, rec_comp]))
            coexpr = lig_expr * rec_expr_c

            src_list.extend((picked_s + int(sender_offset)).tolist())
            dst_list.extend([int(receiver_offset) + rcv] * len(ok_slots))
            dist_list.extend(picked_d.astype(float).tolist())
            coexpr_list.extend(coexpr.astype(float).tolist())
            lrid_list.extend([pid] * len(ok_slots))

    return src_list, dst_list, lrid_list, dist_list, coexpr_list


def build_two_slice_volume_sample(
    current_sample: dict[str, Any],
    next_sample: dict[str, Any] | None,
    *,
    current_slice_id: str,
    next_slice_id: str | None,
    current_output_id: str,
    neighborhood_px: float,
    interslice_px: float,
    include_intra_slice_edges: bool = True,
    include_inter_slice_edges: bool = True,
) -> dict[str, Any]:
    """
    Merge the current slice and the next slice into one local 3D sample window.

    This function is designed for sequential 3D processing:
      - keep current-slice 2D edges
      - optionally add current<->next cross-slice 3D edges
      - do not add next-slice internal 2D edges (they will be handled in the next step)
    """
    cur = current_sample
    nxt = next_sample

    if nxt is not None:
        cur_gene_names = [str(x) for x in cur["gene_names"]]
        nxt_gene_names = [str(x) for x in nxt["gene_names"]]
        if cur_gene_names != nxt_gene_names:
            raise ValueError("Adjacent slices must have identical gene ordering in 3D mode.")

    n0 = int(cur["coords"].shape[0])
    n1 = int(nxt["coords"].shape[0]) if nxt is not None else 0
    total_n = n0 + n1

    expr_raw = [cur["expr_raw"].detach().cpu()]
    expr_log = [cur["expr_log"].detach().cpu()]
    active_mask = [cur["active_mask"].detach().cpu()]
    coords = [cur["coords"].detach().cpu()]
    cell_ids = [str(x) for x in cur.get("cell_ids", [str(i) for i in range(n0)])]
    mask_ids = list(cur["mask_ids"]) if "mask_ids" in cur else _instance_ids(cell_ids)
    node_slice_offset = [0] * n0
    node_slice_id = [str(current_slice_id)] * n0

    if nxt is not None:
        expr_raw.append(nxt["expr_raw"].detach().cpu())
        expr_log.append(nxt["expr_log"].detach().cpu())
        active_mask.append(nxt["active_mask"].detach().cpu())
        coords.append(nxt["coords"].detach().cpu())
        cell_ids.extend([str(x) for x in nxt.get("cell_ids", [str(i) for i in range(n1)])])
        mask_ids.extend(nxt["mask_ids"] if "mask_ids" in nxt else _instance_ids(cell_ids[n0:]))
        node_slice_offset.extend([1] * n1)
        node_slice_id.extend([str(next_slice_id)] * n1)

    expr_raw_t = torch.cat(expr_raw, dim=0).float()
    expr_log_t = torch.cat(expr_log, dim=0).float()
    active_mask_t = torch.cat(active_mask, dim=0)
    coords_t = torch.cat(coords, dim=0).float()
    node_ids_t = torch.arange(total_n, dtype=torch.long)
    node_slice_offset_t = torch.tensor(node_slice_offset, dtype=torch.long)

    src_list: list[int] = []
    dst_list: list[int] = []
    lrid_list: list[int] = []
    dist_list: list[float] = []
    coexpr_list: list[float] = []
    edge_src_slice_offset: list[int] = []
    edge_dst_slice_offset: list[int] = []

    if include_intra_slice_edges:
        ei0 = cur["edge_index"].detach().cpu().long()
        ea0 = cur["edge_attr"].detach().cpu().float()
        if ei0.numel() > 0:
            src_list.extend(ei0[0].tolist())
            dst_list.extend(ei0[1].tolist())
            lrid_list.extend(ea0[:, 2].long().tolist())
            dist_list.extend(ea0[:, 0].float().tolist())
            coexpr_list.extend(ea0[:, 1].float().tolist())
            edge_src_slice_offset.extend([0] * int(ei0.shape[1]))
            edge_dst_slice_offset.extend([0] * int(ei0.shape[1]))

    if include_inter_slice_edges and nxt is not None:
        s01, d01, l01, ds01, c01 = _build_cross_slice_edges(
            cur,
            nxt,
            sender_offset=0,
            receiver_offset=n0,
            neighborhood_px=neighborhood_px,
            interslice_px=interslice_px,
        )
        s10, d10, l10, ds10, c10 = _build_cross_slice_edges(
            nxt,
            cur,
            sender_offset=n0,
            receiver_offset=0,
            neighborhood_px=neighborhood_px,
            interslice_px=interslice_px,
        )

        src_list.extend(s01 + s10)
        dst_list.extend(d01 + d10)
        lrid_list.extend(l01 + l10)
        dist_list.extend(ds01 + ds10)
        coexpr_list.extend(c01 + c10)
        edge_src_slice_offset.extend(([0] * len(s01)) + ([1] * len(s10)))
        edge_dst_slice_offset.extend(([1] * len(d01)) + ([0] * len(d10)))

    if len(src_list) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.float32)
        edge_src_offset_t = torch.zeros((0,), dtype=torch.long)
        edge_dst_offset_t = torch.zeros((0,), dtype=torch.long)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(
            np.stack(
                [
                    np.array(dist_list, dtype=np.float32),
                    np.array(coexpr_list, dtype=np.float32),
                    np.array(lrid_list, dtype=np.float32),
                ],
                axis=1,
            ),
            dtype=torch.float32,
        )
        edge_src_offset_t = torch.tensor(edge_src_slice_offset, dtype=torch.long)
        edge_dst_offset_t = torch.tensor(edge_dst_slice_offset, dtype=torch.long)

    out: dict[str, Any] = {
        "sample_id": str(current_output_id),
        "target_slice_id": str(current_slice_id),
        "next_slice_id": (str(next_slice_id) if next_slice_id is not None else None),
        "he": cur["he"],
        "mask": cur["mask"],
        "he_by_slice_offset": {0: cur["he"], **({1: nxt["he"]} if nxt is not None else {})},
        "mask_by_slice_offset": {0: cur["mask"], **({1: nxt["mask"]} if nxt is not None else {})},
        "cell_ids": cell_ids,
        "mask_ids": mask_ids,
        "node_slice_id": node_slice_id,
        "node_slice_offset": node_slice_offset_t,
        "gene_names": list(cur["gene_names"]),
        "expr_raw": expr_raw_t,
        "expr_log": expr_log_t,
        "active_mask": active_mask_t,
        "coords": coords_t,
        "node_ids": node_ids_t,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_src_slice_offset": edge_src_offset_t,
        "edge_dst_slice_offset": edge_dst_offset_t,
        "lr_pairs": copy.deepcopy(cur["lr_pairs"]),
        "paths": {
            "sample_dir": cur["paths"]["sample_dir"],
            "he_path": cur["paths"]["he_path"],
            "mask_path": cur["paths"]["mask_path"],
            "data_path": cur["paths"]["data_path"],
            "meta_path": cur["paths"]["meta_path"],
            "sample_dirs_by_slice_offset": {
                0: cur["paths"]["sample_dir"],
                **({1: nxt["paths"]["sample_dir"]} if nxt is not None else {}),
            },
        },
        "is_virtual_cells": bool(
            cur.get("is_virtual_cells", False) or (nxt is not None and nxt.get("is_virtual_cells", False))
        ),
        "volume3d": {
            "enabled": True,
            "current_slice_id": str(current_slice_id),
            "next_slice_id": (str(next_slice_id) if next_slice_id is not None else None),
            "interslice_px": float(interslice_px),
        },
    }

    if "cell_types" in cur or (nxt is not None and "cell_types" in nxt):
        out["cell_types"] = list(cur.get("cell_types", [])) + (
            list(nxt.get("cell_types", [])) if nxt is not None else []
        )

    if "virtual_cell_info" in cur:
        out["virtual_cell_info_current"] = copy.deepcopy(cur["virtual_cell_info"])
    if nxt is not None and "virtual_cell_info" in nxt:
        out["virtual_cell_info_next"] = copy.deepcopy(nxt["virtual_cell_info"])

    return out


def _standardize_features(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return x.astype(np.float32, copy=True)
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    return ((x - mu) / (sd + eps)).astype(np.float32, copy=False)


def _pca_project(x: np.ndarray, out_dim: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    d = int(min(max(0, out_dim), x.shape[0] - 1, x.shape[1]))
    if d <= 0:
        return np.zeros((x.shape[0], 0), dtype=np.float32)
    xc = x - np.mean(x, axis=0, keepdims=True)
    try:
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        comp = vt[:d].T
        proj = xc @ comp
    except np.linalg.LinAlgError:
        proj = xc[:, :d]
    return proj.astype(np.float32, copy=False)


def _kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    dist2 = np.sum((x - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(np.sum(dist2))
        if total <= 1e-12 or not np.isfinite(total):
            centers[i] = x[int(rng.integers(0, n))]
            continue
        probs = dist2 / total
        idx = int(rng.choice(n, p=probs))
        centers[i] = x[idx]
        new_dist2 = np.sum((x - centers[i]) ** 2, axis=1)
        dist2 = np.minimum(dist2, new_dist2)
    return centers


def _kmeans_assign(x: np.ndarray, centers: np.ndarray, chunk: int = 4096) -> np.ndarray:
    n = x.shape[0]
    labels = np.empty((n,), dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d2 = np.sum((x[s:e, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[s:e] = np.argmin(d2, axis=1).astype(np.int64)
    return labels


def _run_kmeans(x: np.ndarray, k: int, seed: int, iters: int = 40) -> np.ndarray:
    n = x.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if k <= 1 or n == 1:
        return np.zeros((n,), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    centers = _kmeans_pp_init(x, k, rng)
    labels = np.zeros((n,), dtype=np.int64)
    for _ in range(max(1, int(iters))):
        new_labels = _kmeans_assign(x, centers)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            idx = np.nonzero(labels == j)[0]
            if idx.size == 0:
                centers[j] = x[int(rng.integers(0, n))]
            else:
                centers[j] = np.mean(x[idx], axis=0)
    return labels.astype(np.int64, copy=False)


def _build_spatial_adj(coords_xy: np.ndarray, knn_k: int) -> list[list[int]]:
    n = int(coords_xy.shape[0])
    if n == 0:
        return []
    k = max(1, min(int(knn_k), n - 1)) if n > 1 else 1
    if n == 1:
        return [[]]
    tree = cKDTree(coords_xy)
    _, nbrs = tree.query(coords_xy, k=k + 1)
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in np.asarray(nbrs[i]).tolist():
            j = int(j)
            if j == i or j < 0 or j >= n:
                continue
            adj[i].append(j)
            adj[j].append(i)
    for i in range(n):
        if adj[i]:
            adj[i] = sorted(set(adj[i]))
    return adj


def _spatial_majority_smooth(labels: np.ndarray, adj: list[list[int]], iters: int = 2) -> np.ndarray:
    out = labels.astype(np.int64, copy=True)
    if out.size == 0:
        return out
    for _ in range(max(0, int(iters))):
        changed = False
        new_labels = out.copy()
        for i, nbrs in enumerate(adj):
            if not nbrs:
                continue
            vals = out[np.asarray(nbrs, dtype=np.int64)]
            uniq, cnt = np.unique(vals, return_counts=True)
            best_idx = int(np.argmax(cnt))
            if cnt[best_idx] > max(1, len(nbrs) // 2) and uniq[best_idx] != out[i]:
                new_labels[i] = uniq[best_idx]
                changed = True
        out = new_labels
        if not changed:
            break
    return out


def _split_by_connectivity(labels: np.ndarray, adj: list[list[int]]) -> np.ndarray:
    n = int(labels.shape[0])
    if n == 0:
        return labels.astype(np.int64, copy=True)
    new_labels = np.full((n,), -1, dtype=np.int64)
    next_id = 0
    for old in np.unique(labels):
        members = np.nonzero(labels == old)[0]
        member_set = set(int(x) for x in members.tolist())
        seen: set[int] = set()
        for start in members.tolist():
            if int(start) in seen:
                continue
            stack = [int(start)]
            comp: list[int] = []
            seen.add(int(start))
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    nb = int(nb)
                    if nb in member_set and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            new_labels[np.asarray(comp, dtype=np.int64)] = next_id
            next_id += 1
    return new_labels


def _remap_labels_contiguous(labels: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels).astype(np.int64)
    out = np.empty_like(labels, dtype=np.int64)
    for new_id, old_id in enumerate(uniq):
        out[labels == old_id] = int(new_id)
    return out


def _cluster_cells_for_virtual_nodes(
    coords_np: np.ndarray,
    expr_log: np.ndarray,
    *,
    target_cells_per_cluster: int,
    seed: int = 7,
) -> np.ndarray:
    n = int(coords_np.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    target = max(1, int(target_cells_per_cluster))
    k = int(math.ceil(float(n) / float(target)))
    k = max(1, min(k, n))

    coords_feat = _standardize_features(coords_np.astype(np.float32, copy=False))
    expr_proj = _pca_project(expr_log.astype(np.float32, copy=False), out_dim=8)
    expr_feat = (
        _standardize_features(expr_proj) if expr_proj.shape[1] > 0 else np.zeros((n, 0), dtype=np.float32)
    )
    joint = np.concatenate([coords_feat, 0.7 * expr_feat], axis=1) if expr_feat.shape[1] > 0 else coords_feat

    labels = _run_kmeans(joint, k=k, seed=int(seed), iters=50)
    adj = _build_spatial_adj(coords_np.astype(np.float32, copy=False), knn_k=min(max(6, target), 20))
    labels = _spatial_majority_smooth(labels, adj, iters=2)
    labels = _split_by_connectivity(labels, adj)
    labels = _remap_labels_contiguous(labels)
    return labels.astype(np.int64, copy=False)


def _estimate_base_cell_radius(mask: np.ndarray) -> float:
    flat = np.asarray(mask).reshape(-1)
    if flat.size == 0:
        return 6.0
    labels, counts = np.unique(flat, return_counts=True)
    areas = counts[labels > 0]
    if areas.size == 0:
        return 6.0
    median_area = float(np.median(areas))
    return float(max(3.0, np.sqrt(median_area / (np.pi + 1e-12))))


def _build_virtual_mask(
    mask_shape: tuple[int, int], centers_xy: np.ndarray, cluster_sizes: np.ndarray, base_radius: float
) -> np.ndarray:
    h, w = int(mask_shape[0]), int(mask_shape[1])
    out = np.zeros((h, w), dtype=np.int32)
    best = np.full((h, w), np.inf, dtype=np.float32)
    for idx, (xy, csz) in enumerate(zip(centers_xy, cluster_sizes), start=1):
        cx = float(xy[0])
        cy = float(xy[1])
        radius = float(base_radius * np.sqrt(max(1.0, float(csz))) * 0.85)
        radius = float(np.clip(radius, base_radius * 0.7, base_radius * 4.5))
        x0 = max(0, int(np.floor(cx - radius)))
        x1 = min(w, int(np.ceil(cx + radius + 1)))
        y0 = max(0, int(np.floor(cy - radius)))
        y1 = min(h, int(np.ceil(cy + radius + 1)))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        keep = d2 <= (radius**2)
        patch_best = best[y0:y1, x0:x1]
        patch_out = out[y0:y1, x0:x1]
        update = keep & (d2 < patch_best)
        patch_best[update] = d2[update].astype(np.float32, copy=False)
        patch_out[update] = int(idx)
    return out


def _aggregate_cells(
    cells: _Cells, expr_log: np.ndarray, mask: np.ndarray, cells_per_virtual_cell: int
) -> tuple[_Cells, np.ndarray, dict]:
    """Form virtual cells in memory so input folders remain read-only."""
    coords_np, expr_raw = cells.coordinates, cells.expression
    cell_ids, cell_types = cells.cell_ids, cells.cell_types
    labels = _cluster_cells_for_virtual_nodes(
        coords_np=coords_np,
        expr_log=expr_log,
        target_cells_per_cluster=int(cells_per_virtual_cell),
        seed=7,
    )
    labels = _remap_labels_contiguous(labels)
    num_virtual = int(labels.max()) + 1 if labels.size else 0

    cluster_sizes = np.bincount(labels, minlength=num_virtual).astype(np.int64)
    coords_virtual = np.zeros((num_virtual, 2), dtype=np.float32)
    expr_virtual = np.zeros((num_virtual, expr_raw.shape[1]), dtype=np.float32)
    member_ids: list[str] = []
    majority_types: list[str] = []
    for k in range(num_virtual):
        idx = np.nonzero(labels == k)[0]
        coords_virtual[k] = np.mean(coords_np[idx], axis=0).astype(np.float32, copy=False)
        expr_virtual[k] = np.mean(expr_raw[idx], axis=0).astype(np.float32, copy=False)
        member_ids.append("|".join([str(cell_ids[i]) for i in idx.tolist()]))
        if cell_types is not None and len(cell_types) == len(cell_ids):
            vals, cnt = np.unique(np.asarray(cell_types, dtype=object)[idx], return_counts=True)
            majority_types.append(str(vals[int(np.argmax(cnt))]))
        else:
            majority_types.append("")

    ids = list(range(1, num_virtual + 1))
    aggregate = _Cells(
        expr_virtual,
        cells.genes,
        coords_virtual,
        list(map(str, ids)),
        ids,
        majority_types if any(majority_types) else None,
    )
    virtual_mask = _build_virtual_mask(
        mask.shape, coords_virtual, cluster_sizes, base_radius=_estimate_base_cell_radius(mask)
    )
    return (
        aggregate,
        virtual_mask,
        {
            "num_original_cells": len(cell_ids),
            "num_virtual_cells": num_virtual,
            "cells_per_virtual_cell": cells_per_virtual_cell,
            "member_ids": member_ids,
        },
    )


class CCCGraphDataset(Dataset):
    """Read one directed candidate graph per registered tissue sample."""

    def __init__(
        self,
        root_dir: str,
        sample_id: str | None = None,
        sample_ids: list[str] | None = None,
        lr_pairs_path: str | None = None,
        mpp: float = 0.5,
        neighborhood_um: float = 300.0,
        neighborhood_px: float | None = None,
        quantile_norm: bool = True,
        active_percentile: float = 98.5,
        cache_graph: bool = True,
        mmap_he: bool = True,
        device: str | None = None,
        cell_aggregation_enabled: bool = False,
        cells_per_virtual_cell: int = 10,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"root_dir not found: {self.root_dir}")

        if lr_pairs_path is None:
            for name in ["lr_pairs.csv", "Lr_pairs.csv", "LR_pairs.csv"]:
                cand = self.root_dir / name
                if cand.exists():
                    lr_pairs_path = str(cand)
                    break
        if lr_pairs_path is None:
            raise FileNotFoundError(
                "lr_pairs_path not provided and not found under root_dir (expected lr_pairs.csv)."
            )

        self.lr_pairs_path = Path(lr_pairs_path)
        self.lr_specs = _load_lr_pairs(self.lr_pairs_path)

        self.active_percentile = float(active_percentile)
        self.mpp = float(mpp)
        self.neighborhood_um = float(neighborhood_um)
        self.neighborhood_px = (
            float(neighborhood_px) if neighborhood_px is not None else (self.neighborhood_um / self.mpp)
        )
        self.quantile_norm = bool(quantile_norm)
        self.cache_graph = bool(cache_graph)
        self.mmap_he = bool(mmap_he)
        self.device = device
        self.cell_aggregation_enabled = bool(cell_aggregation_enabled)
        self.cells_per_virtual_cell = max(1, int(cells_per_virtual_cell))

        # A root can contain multiple samples or be a sample directory itself.
        self.sample_dirs: list[Path] = []

        def _is_valid_sample_dir(p: Path) -> bool:
            if not p.is_dir():
                return False
            if not (p / "HE.npy").exists():
                return False
            try:
                data_path, _ = _find_data_meta_tables(p)
            except FileNotFoundError:
                return False
            return data_path.suffix.lower() == ".h5ad" or (p / "mask.npy").is_file()

        # case (2): root_dir is itself a sample folder
        if _is_valid_sample_dir(self.root_dir):
            self.sample_dirs = [self.root_dir]
        else:
            # case (1): scan subfolders
            for p in sorted(self.root_dir.iterdir()):
                if _is_valid_sample_dir(p):
                    self.sample_dirs.append(p)

        # optional filtering by sample_id / sample_ids
        if sample_id is not None and str(sample_id).strip() != "":
            want = str(sample_id).strip()
            self.sample_dirs = [p for p in self.sample_dirs if p.name == want]

        if sample_ids is not None and len(sample_ids) > 0:
            want_set = {str(s).strip() for s in sample_ids if str(s).strip() != ""}
            self.sample_dirs = [p for p in self.sample_dirs if p.name in want_set]

        if len(self.sample_dirs) == 0:
            raise FileNotFoundError(
                f"No valid sample folders found under {self.root_dir}. "
                "Expected HE.npy and one .h5ad file with an instance mask in "
                "adata.uns['instance_mask'] or mask.npy. Legacy tables require mask.npy. "
                "Tip: if you only want to run one sample, you can set root_dir directly to that sample folder."
            )
        self._cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.sample_dirs)

    def get_he(self, idx: int) -> np.ndarray:
        return self[idx]["he"]

    def get_mask(self, idx: int) -> np.ndarray:
        return self[idx]["mask"]

    def get_graph(self, idx: int) -> dict[str, torch.Tensor]:
        item = self[idx]
        return {
            "node_ids": item["node_ids"],
            "coords": item["coords"],
            "edge_index": item["edge_index"],
            "edge_attr": item["edge_attr"],
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.cache_graph and idx in self._cache:
            return self._cache[idx]

        sample_dir = self.sample_dirs[idx]
        sample_id = sample_dir.name

        he_path = sample_dir / "HE.npy"
        he = validate_rgb(np.load(he_path, mmap_mode="r" if self.mmap_he else None), he_path)
        data_path, meta_path = _find_data_meta_tables(sample_dir)
        cells = _read_cells(data_path, meta_path)
        if cells.instance_mask is not None:
            mask_path = data_path
            raw_mask = np.asarray(cells.instance_mask)
        else:
            mask_path = sample_dir / "mask.npy"
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Provide adata.uns['instance_mask'] or a mask.npy file in {sample_dir}."
                )
            raw_mask = np.load(mask_path, mmap_mode="r" if self.mmap_he else None)
        if he.shape[:2] != raw_mask.shape:
            raise ValueError("The 2D instance mask must match the height and width of HE.npy.")
        height, width = he.shape[:2]
        if np.any(cells.coordinates < 0) or np.any(cells.coordinates >= (width, height)):
            raise ValueError(
                f"Cell coordinates must lie inside {he_path.name} ({width} × {height} pixels). "
                "Check registration and the (x, y) pixel order."
            )
        if self.quantile_norm and cells.normalized_expression is not None:
            expr_log = cells.normalized_expression
        else:
            expr_log = np.log1p(cells.expression)
            if self.quantile_norm:
                expr_log = _quantile_normalize_rows(expr_log)

        mask = raw_mask
        if self.cell_aggregation_enabled:
            cells, mask, virtual_info = _aggregate_cells(
                cells, expr_log, raw_mask, self.cells_per_virtual_cell
            )
            expr_log = np.log1p(cells.expression)
            if self.quantile_norm:
                expr_log = _quantile_normalize_rows(expr_log)

        cell_ids = cells.cell_ids
        cell_types = cells.cell_types
        gene_cols = cells.genes
        coords_np = cells.coordinates
        expr_raw = cells.expression
        n = coords_np.shape[0]

        active_mask = _build_active_mask(expr_log, self.active_percentile)  # [N,G]
        gene_to_idx = {str(g): i for i, g in enumerate(gene_cols)}

        # split LR into simple & complex
        simple_pairs = []  # (pair_id, lig_idx, rec_idx)
        complex_pairs = []  # (pair_id, lig_idx_list, rec_idx_list)
        kept_specs: list[LRSpec] = []

        for spec in self.lr_specs:
            lig_parts = list(spec.ligand_parts)
            rec_parts = list(spec.receptor_parts)
            if any(p not in gene_to_idx for p in lig_parts) or any(p not in gene_to_idx for p in rec_parts):
                continue
            kept_specs.append(spec)
            lig_idx_list = [gene_to_idx[p] for p in lig_parts]
            rec_idx_list = [gene_to_idx[p] for p in rec_parts]
            if len(lig_idx_list) == 1 and len(rec_idx_list) == 1:
                simple_pairs.append((spec.pair_id, lig_idx_list[0], rec_idx_list[0]))
            else:
                complex_pairs.append((spec.pair_id, lig_idx_list, rec_idx_list))

        if len(kept_specs) == 0:
            raise ValueError("No LR pairs remain after matching gene names with expression columns.")

        # radius neighbors
        nbr_idx_list, nbr_dist_list = _compute_radius_neighbors(coords_np, radius_px=self.neighborhood_px)

        # build multi-edges
        src_list: list[int] = []
        dst_list: list[int] = []
        lrid_list: list[int] = []
        dist_list: list[float] = []
        coexpr_list: list[float] = []

        if simple_pairs:
            pair_ids = np.array([p[0] for p in simple_pairs], dtype=np.int64)
            lig_idx = np.array([p[1] for p in simple_pairs], dtype=np.int64)
            rec_idx = np.array([p[2] for p in simple_pairs], dtype=np.int64)

        for rcv in range(n):  # receiver
            senders = nbr_idx_list[rcv]
            dists = nbr_dist_list[rcv]
            if senders.size == 0:
                continue

            # simple pairs
            if simple_pairs:
                rec_active = active_mask[rcv, rec_idx]  # [K]
                rec_expr = expr_log[rcv, rec_idx]  # [K]
                lig_active = active_mask[senders][:, lig_idx]  # [S,K]
                keep = lig_active & rec_active[None, :]  # [S,K]

                s_slot, k_slot = np.nonzero(keep)
                if s_slot.size > 0:
                    picked_s = senders[s_slot]
                    picked_d = dists[s_slot]
                    picked_pid = pair_ids[k_slot]

                    lig_expr = expr_log[picked_s, lig_idx[k_slot]]
                    rec_expr_p = rec_expr[k_slot]
                    coexpr = lig_expr * rec_expr_p

                    src_list.extend(picked_s.tolist())
                    dst_list.extend([rcv] * int(s_slot.size))
                    dist_list.extend(picked_d.astype(float).tolist())
                    coexpr_list.extend(coexpr.astype(float).tolist())
                    lrid_list.extend(picked_pid.tolist())

            # complex pairs (AND across subunits)
            for pid, lig_comp, rec_comp in complex_pairs:
                if not bool(active_mask[rcv, rec_comp].all()):
                    continue
                send_ok = active_mask[senders][:, lig_comp].all(axis=1)
                if not np.any(send_ok):
                    continue
                ok_slots = np.nonzero(send_ok)[0]
                picked_s = senders[ok_slots]
                picked_d = dists[ok_slots]

                lig_expr = np.min(expr_log[picked_s][:, lig_comp], axis=1)
                rec_expr_c = float(np.min(expr_log[rcv, rec_comp]))
                coexpr = lig_expr * rec_expr_c

                src_list.extend(picked_s.tolist())
                dst_list.extend([rcv] * len(ok_slots))
                dist_list.extend(picked_d.astype(float).tolist())
                coexpr_list.extend(coexpr.astype(float).tolist())
                lrid_list.extend([pid] * len(ok_slots))

        # tensors
        if len(src_list) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 3), dtype=torch.float32)
        else:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_attr = torch.tensor(
                np.stack(
                    [
                        np.array(dist_list, np.float32),
                        np.array(coexpr_list, np.float32),
                        np.array(lrid_list, np.float32),
                    ],
                    axis=1,
                ),
                dtype=torch.float32,
            )

        node_ids = torch.arange(n, dtype=torch.long)

        out: dict[str, Any] = {
            "sample_id": sample_id,
            "he": he,
            "mask": mask,
            "cell_ids": cell_ids,
            "mask_ids": cells.mask_ids,
            "gene_names": [str(g) for g in gene_cols],
            "expr_raw": torch.from_numpy(expr_raw).float(),
            "expr_log": torch.from_numpy(expr_log).float(),
            "active_mask": torch.from_numpy(active_mask),
            "coords": torch.from_numpy(coords_np).float(),
            "node_ids": node_ids,
            "edge_index": edge_index,
            "edge_attr": edge_attr,  # [distance_px, coexpr, lr_id]
            "lr_pairs": {
                "lr_pairs_path": str(self.lr_pairs_path),
                "active_percentile": float(self.active_percentile),
                "pairs_kept": [
                    {
                        "pair_id": spec.pair_id,
                        "ligand": spec.ligand_raw,
                        "receptor": spec.receptor_raw,
                        "ligand_parts": list(spec.ligand_parts),
                        "receptor_parts": list(spec.receptor_parts),
                        "pathway": spec.pathway,
                        "mechanism": spec.mechanism,
                    }
                    for spec in kept_specs
                ],
            },
            "paths": {
                "sample_dir": str(sample_dir),
                "he_path": str(he_path),
                "mask_path": str(mask_path),
                "raw_mask_path": str(mask_path),
                "data_path": str(data_path),
                "meta_path": str(meta_path),
            },
            "is_virtual_cells": self.cell_aggregation_enabled,
        }

        if self.cell_aggregation_enabled:
            out["virtual_cell_info"] = virtual_info

        if cell_types is not None:
            out["cell_types"] = cell_types

        if self.device is not None:
            dev = torch.device(self.device)
            out["expr_raw"] = out["expr_raw"].to(dev, non_blocking=True)
            out["expr_log"] = out["expr_log"].to(dev, non_blocking=True)
            out["active_mask"] = out["active_mask"].to(dev, non_blocking=True)
            out["coords"] = out["coords"].to(dev, non_blocking=True)
            out["node_ids"] = out["node_ids"].to(dev, non_blocking=True)
            out["edge_index"] = out["edge_index"].to(dev, non_blocking=True)
            out["edge_attr"] = out["edge_attr"].to(dev, non_blocking=True)

        if self.cache_graph:
            self._cache[idx] = out
        return out
