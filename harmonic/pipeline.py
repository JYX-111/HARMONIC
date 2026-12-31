"""Build the spatial graph, train on retained edges and score the full graph."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .cmi import CMIGraphBuilder
from .config import config_for_export, load_config
from .dataset import CCCGraphDataset, build_two_slice_volume_sample
from .histology import (
    HEEncoderWrapper,
    load_global_he_image,
    load_prov_gigapath_tile_encoder,
)
from .losses import (
    _retained_indices,
    _retained_mse,
    bpr_ranking_loss,
    build_cmi_target,
    sample_rank_pairs_same_src,
)
from .models import (
    EdgeAwareEncoder,
    EdgeDecoder,
    NodeFeatureEncoder,
    aggregate_strength,
    build_cell_he_patches,
    build_lr_meta_map,
    build_volume3d_he_patches,
    degree_stats,
    global_topk_mask,
    minmax_01,
)
from .morphology import compute_cell_morph_features
from .niches import build_small_spatial_clusters


def set_seed(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sample_output_dir(cfg: dict, sample_id: str) -> Path:
    root = Path(cfg["output"]["out_dir"]) / sample_id
    return ensure_dir(root / "meta_cells" if cfg["cell_aggregation"]["enabled"] else root)


def stable_hash_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _array_digest(value: Any) -> str:
    """Include data and order, even for samples sharing the same graph dimensions."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    digest = hashlib.sha256(str((a.shape, a.dtype)).encode())
    # Expression tables can be column-major. Bound the temporary row copy.
    for start in range(0, len(a), 512):
        digest.update(np.ascontiguousarray(a[start : start + 512]))
    return digest.hexdigest()


def _image_sources(sample: dict[str, Any], global_he_path: str) -> list:
    """Track the current tile and any external mosaics or adjacent H&E files."""
    paths = sample.get("paths", {})
    files = []
    if global_he_path:
        files.append(Path(global_he_path))
    if not global_he_path and "global_he_by_slice_offset" not in sample and paths.get("sample_dir"):
        files.extend(sorted(Path(paths["sample_dir"]).parent.glob("*_*/HE.npy")))
    stamps = []
    for p in files:
        st = p.stat()
        stamps.append((str(p), st.st_size, st.st_mtime_ns))
    images = []
    for key in ("he_by_slice_offset", "global_he_by_slice_offset"):
        for offset, img in sorted(sample.get(key, {}).items()):
            images.append((key, offset, _array_digest(img)))
    if "he_by_slice_offset" not in sample:
        images.append(("he", 0, _array_digest(sample["he"])))
    return [stamps, images]


def cmi_cache_path(cfg: dict[str, Any], sample_id: str, sample: dict[str, Any], global_he_path: str) -> Path:
    ccfg = cfg.get("cmi", {})
    dcfg = cfg.get("dataset", {})
    vcfg = cfg.get("volume_3d", {})
    cache_root = Path(cfg["output"]["out_dir"]) / "_cache" / "cmi"
    key = {
        "version": "cmi_v7_local_receiver_mask",
        "exclude_target_cell": True,
        "instance_masks": [
            (int(off), _array_digest(mask))
            for off, mask in sorted(sample.get("mask_by_slice_offset", {0: sample.get("mask")}).items())
            if mask is not None
        ],
        "node_slice_offset": _array_digest(sample["node_slice_offset"])
        if sample.get("node_slice_offset") is not None
        else None,
        "seed": int(cfg.get("seed", 7)),
        "mpp": float(dcfg.get("mpp", 0.5)),
        "features": {
            name: _array_digest(sample[name])
            for name in (
                "expr_log",
                "coords",
                "morph_feat_cpu",
                "precomputed_cluster_id",
                "edge_index",
                "edge_attr",
            )
        },
        "cell_ids": list(map(str, sample["cell_ids"])),
        "mask_ids": list(map(int, sample.get("mask_ids", []))),
        "genes": sample.get("gene_names"),
        "lr": sample["lr_pairs"]["pairs_kept"],
        "images": _image_sources(sample, global_he_path),
        "sample_id": str(sample_id),
        "dataset_root": str(dcfg.get("root", "")),
        "dataset_sample_id": str(dcfg.get("sample_id", "")),
        "volume_3d": vcfg,
        "N": int(sample["coords"].shape[0]),
        "E": int(sample["edge_index"].shape[1]),
        "edge_shape": tuple(sample["edge_attr"].shape),
        "cmi": {
            k: ccfg.get(k)
            for k in [
                "hf_model_id",
                "timm_prefix",
                "encoder_input_size",
                "normalize_imagenet",
                "enc_out_dim",
                "z_proj_dim",
                "h_proj_dim",
                "shrinkage",
                "min_edges_per_lr",
                "cluster_knn",
                "cluster_max_edge_dist_px",
                "tile_size_px",
                "patch_batch_size",
                "patch_max_batch_mb",
                "local_um",
                "global_um",
                "node_patch_um",
                "global_center_fallback",
                "local_global_ridge",
                "expr_pca_dim",
                "modality_weights",
            ]
        },
        "global_he_path": str(global_he_path),
        "morph_dim": int(sample.get("morph_feat_cpu", torch.empty((0, 0))).shape[1])
        if isinstance(sample.get("morph_feat_cpu", None), torch.Tensor)
        else 0,
    }
    return cache_root / f"{sample_id}_{stable_hash_obj(key)}.pt"


def cfg_get_int(d: dict[str, Any], key: str, default: int) -> int:
    """Config int getter that treats explicit null/None as missing."""
    v = d.get(key, default)
    if v is None:
        v = default
    if isinstance(v, str) and v.strip() == "":
        v = default
    return int(v)


def attach_precomputed_cmi_clusters(sample: dict[str, Any], ccfg: dict[str, Any]) -> None:
    coords = sample["coords"].detach().cpu().numpy()
    node_slice_offset_t = sample.get("node_slice_offset", None)
    if isinstance(node_slice_offset_t, torch.Tensor):
        node_slice_offset = node_slice_offset_t.detach().cpu().numpy().astype(np.int64)
    elif node_slice_offset_t is not None:
        node_slice_offset = np.asarray(node_slice_offset_t, dtype=np.int64)
    else:
        node_slice_offset = np.zeros((coords.shape[0],), dtype=np.int64)
    interslice_px = float(sample.get("volume3d", {}).get("interslice_px", 0.0))
    use_z = sample.get("volume3d", {}).get("use_z_in_clustering", True)
    coords_z = (
        node_slice_offset.astype(np.float32) * interslice_px
        if use_z and np.any(node_slice_offset != 0)
        else None
    )
    cluster_id, cluster_members = build_small_spatial_clusters(
        coords,
        coords_z=coords_z,
        expr_features=sample["expr_log"].detach().cpu().numpy(),
        morph_features=sample["morph_feat_cpu"].detach().cpu().numpy(),
        expr_pca_dim=int(ccfg.get("expr_pca_dim", 16)),
        modality_weights=ccfg.get("modality_weights", (1.0, 1.0, 1.0)),
        target_size=int(ccfg.get("cluster_target", 15)),
        max_size=int(ccfg.get("cluster_max", 25)),
        knn_k=int(ccfg.get("cluster_knn", 20)),
        max_edge_dist_px=float(ccfg.get("cluster_max_edge_dist_px", 120.0)),
        k_range=(4, 8),
        smooth_iters=2,
        enforce_connectivity=False,
        knn_workers=int(ccfg.get("cluster_knn_workers", 1)),
    )
    sample["precomputed_cluster_id"] = cluster_id.astype(np.int64, copy=False)
    sample["precomputed_cluster_members"] = [np.asarray(x, dtype=np.int64) for x in cluster_members]


def _cell_context(result: dict[str, Any], n: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep architecture per cell. The encoder looks up receivers in each view."""
    local = result["local_context"].detach().cpu().float()
    global_ = result["global_context"].detach().cpu().float()
    if local.shape != (n, dim) or global_.shape != (n, dim):
        raise ValueError(f"Expected local and global H&E features of shape {(n, dim)}.")
    if not (torch.isfinite(local).all() and torch.isfinite(global_).all()):
        raise ValueError("Non-finite local or global H&E features.")
    return local, global_


def gpu_mem_str() -> str:
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / (1024**3)
        r = torch.cuda.memory_reserved() / (1024**3)
        return f"cuda alloc={a:.2f}GB reserved={r:.2f}GB"
    return "cuda n/a"


# Chunked decoder forward (to avoid OOM when E is huge)


def decoder_forward_chunked(
    decoder: nn.Module,
    z: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr6: torch.Tensor,
    chunk_size: int = 200_000,
) -> torch.Tensor:
    """
    Chunked forward for EdgeDecoder to avoid CUDA OOM.
    Returns a 1D tensor of logits on the same device as inputs.
    """
    E = int(edge_index.size(1))
    outs: list[torch.Tensor] = []
    for s in range(0, E, chunk_size):
        e = min(E, s + chunk_size)
        out = decoder(z, edge_index[:, s:e], edge_attr6[s:e])
        outs.append(out)
    return torch.cat(outs, dim=0)


def np_stats(arr: np.ndarray, name: str, percentiles=(0, 1, 5, 25, 50, 75, 95, 99, 100)) -> dict[str, Any]:
    arr = np.asarray(arr)
    if arr.size == 0:
        return {"name": name, "size": 0}
    ps = np.percentile(arr, list(percentiles)).tolist()
    return {
        "name": name,
        "size": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "percentiles": {str(p): float(v) for p, v in zip(percentiles, ps)},
    }


def infer_dataset_id_from_root(root_dir: str | Path) -> str:
    p = Path(root_dir)
    return p.name


def is_volume_3d_enabled(cfg: dict[str, Any]) -> bool:
    return bool(cfg.get("volume_3d", {}).get("enabled", False))


def get_volume3d_slice_ids(cfg: dict[str, Any]) -> list[str]:
    return [str(x).strip() for x in cfg.get("volume_3d", {}).get("slice_ids", []) if str(x).strip() != ""]


def make_output_sample_id_for_3d(pos: int, slice_id: str) -> str:
    return f"{int(pos):03d}_{slice_id}"


def resolve_volume3d_global_he_path(cfg: dict[str, Any], slice_id: str) -> str | None:
    vcfg = cfg.get("volume_3d", {})
    if not bool(vcfg.get("enabled", False)):
        return None
    root = str(cfg.get("dataset", {}).get("root", ""))
    filename = str(vcfg.get("global_he_filename", "")).strip()
    if filename:
        return str(Path(root) / str(slice_id) / filename)
    template = str(vcfg.get("global_he_path_template", "")).strip()
    if template:
        return template.format(root=root, slice_id=str(slice_id))
    return None


@torch.no_grad()
def _compute_cmi(cfg, sample, image_encoder, global_he_path, device, proj_device):
    """Refresh all dependency features in candidate-edge order, outside autograd."""
    ccfg = cfg["cmi"]
    dcfg = cfg.get("dataset", {})
    builder = CMIGraphBuilder(
        he_encoder=image_encoder,
        enc_out_dim=int(ccfg["enc_out_dim"]),
        extra_he_dim=sample["morph_feat_cpu"].shape[1],
        device=str(device),
        proj_device=proj_device,
        z_proj_dim=int(ccfg.get("z_proj_dim", 16)),
        h_proj_dim=int(ccfg.get("h_proj_dim", 16)),
        shrinkage=float(ccfg.get("shrinkage", 1e-3)),
        local_global_ridge=float(ccfg.get("local_global_ridge", 1e-3)),
        min_edges_per_lr=int(ccfg.get("min_edges_per_lr", 20)),
        return_debug=False,
    )
    was_training = image_encoder.training
    image_encoder.eval()
    try:
        out = builder(
            sample,
            cluster_target=int(ccfg.get("cluster_target", 15)),
            cluster_max=int(ccfg.get("cluster_max", 25)),
            cluster_knn=int(ccfg.get("cluster_knn", 20)),
            cluster_max_edge_dist_px=float(ccfg.get("cluster_max_edge_dist_px", 120.0)),
            mpp=float(dcfg.get("mpp", 0.5)),
            local_um=float(ccfg.get("local_um", 250.0)),
            global_um=float(ccfg.get("global_um", 1000.0)),
            node_patch_um=float(ccfg.get("node_patch_um", ccfg.get("node_um", 80.0))),
            tile_size_px=ccfg.get("tile_size_px"),
            global_center_fallback=str(ccfg.get("global_center_fallback", "repeat")),
            global_he_path=global_he_path,
            patch_batch_size=int(ccfg.get("patch_batch_size", 64)),
            patch_max_batch_mb=float(ccfg.get("patch_max_batch_mb", 256.0)),
            amp=True,
        )
    finally:
        image_encoder.train(was_training)
    context = _cell_context(out, len(sample["coords"]), int(ccfg.get("z_proj_dim", 16)))
    return {
        **{k: out[k].detach().cpu() for k in ("I1", "I2", "I3")},
        "local_context": context[0],
        "global_context": context[1],
        "cluster_id": torch.as_tensor(out["cluster_id"]),
    }


def build_graph_and_features(
    cfg: dict[str, Any],
    device: torch.device,
    proj_device: str,
    target_slice_id: str | None = None,
    next_slice_id: str | None = None,
    target_pos: int | None = None,
):
    dcfg = cfg["dataset"]
    vcfg = cfg.get("volume_3d", {})
    volume_3d = bool(vcfg.get("enabled", False))

    ds = CCCGraphDataset(
        root_dir=dcfg["root"],
        sample_id=None if volume_3d else dcfg.get("sample_id", None),
        sample_ids=None if volume_3d else dcfg.get("sample_ids", None),
        lr_pairs_path=dcfg.get("lr_pairs_path", None),
        mpp=float(dcfg.get("mpp", 0.5)),
        neighborhood_um=float(dcfg.get("neighborhood_um", 300.0)),
        neighborhood_px=dcfg.get("neighborhood_px", None),
        quantile_norm=bool(dcfg.get("quantile_norm", True)),
        active_percentile=float(dcfg.get("active_percentile", 98.0)),
        cache_graph=bool(dcfg.get("cache_graph", True)),
        device=None,
        cell_aggregation_enabled=bool(cfg.get("cell_aggregation", {}).get("enabled", False)),
        cells_per_virtual_cell=int(cfg.get("cell_aggregation", {}).get("cells_per_virtual_cell", 10)),
        local_um=cfg["histology"]["local_um"],
    )

    if volume_3d:
        if target_slice_id is None:
            raise ValueError("3D mode requires target_slice_id.")
        sample_dir_to_idx = {p.name: i for i, p in enumerate(ds.sample_dirs)}
        if str(target_slice_id) not in sample_dir_to_idx:
            raise KeyError(f"target slice not found under dataset root: {target_slice_id}")
        current_sample = ds[sample_dir_to_idx[str(target_slice_id)]]
        next_sample = None
        if next_slice_id is not None:
            if str(next_slice_id) not in sample_dir_to_idx:
                raise KeyError(f"next slice not found under dataset root: {next_slice_id}")
            next_sample = ds[sample_dir_to_idx[str(next_slice_id)]]

        current_output_id = make_output_sample_id_for_3d(int(target_pos or 0), str(target_slice_id))
        neighborhood_px = (
            float(dcfg.get("neighborhood_px"))
            if dcfg.get("neighborhood_px", None) is not None
            else float(dcfg.get("neighborhood_um", 300.0)) / max(float(dcfg.get("mpp", 0.5)), 1e-6)
        )
        interslice_px = float(vcfg.get("interslice_um", 0.0)) / max(float(dcfg.get("mpp", 0.5)), 1e-6)
        sample = build_two_slice_volume_sample(
            current_sample,
            next_sample,
            current_slice_id=str(target_slice_id),
            next_slice_id=(str(next_slice_id) if next_slice_id is not None else None),
            current_output_id=current_output_id,
            neighborhood_px=neighborhood_px,
            interslice_px=interslice_px,
            include_intra_slice_edges=bool(vcfg.get("include_intra_slice_edges", True)),
            include_inter_slice_edges=bool(vcfg.get("include_inter_slice_edges", True)),
        )
        sample["volume3d"]["use_z_in_clustering"] = bool(vcfg.get("use_z_in_clustering", True))
        sample_id = str(sample["sample_id"])
    else:
        sample = ds[0]
        sample_id = str(sample["sample_id"])

    ei, ea3 = sample["edge_index"].cpu(), sample["edge_attr"].cpu()
    if ei.shape[1] == 0:
        raise ValueError(
            f"No candidate LR edges for {sample_id}. Check LR expression, dataset.active_percentile, "
            "dataset.mpp and dataset.neighborhood_um."
        )

    if volume_3d:
        morph_parts: list[np.ndarray] = []
        morph_names: list[str] = []
        for sub_sample in [current_sample] + ([next_sample] if next_sample is not None else []):
            if sub_sample is None:
                continue
            sub_morph_np, sub_names = compute_cell_morph_features(
                np.asarray(sub_sample["mask"]),
                sub_sample.get("mask_ids", sub_sample["cell_ids"]),
                standardize=True,
            )
            if not morph_names:
                morph_names = list(sub_names)
            morph_parts.append(sub_morph_np.astype(np.float32, copy=False))
        morph_np = np.concatenate(morph_parts, axis=0) if morph_parts else np.zeros((0, 0), dtype=np.float32)
    else:
        mask_np = np.asarray(sample["mask"])
        cell_ids = sample.get("mask_ids", sample["cell_ids"])
        morph_np, morph_names = compute_cell_morph_features(mask_np, cell_ids, standardize=True)
    morph_feat_cpu = torch.from_numpy(morph_np).float()  # [N,K]
    sample["morph_feat_cpu"] = morph_feat_cpu
    sample["morph_feat"] = morph_feat_cpu  # alias (will be moved to device for CMI)

    sample["morph_feature_names"] = morph_names
    if bool(cfg.get("output", {}).get("save_full_outputs", True)):
        out_base = _sample_output_dir(cfg, sample_id)
        (out_base / "morph_feature_names.txt").write_text("\n".join(morph_names), encoding="utf-8")

    ccfg = cfg["cmi"]
    attach_precomputed_cmi_clusters(sample, ccfg)
    global_he_path = ""
    if volume_3d:
        global_he_by_slice: dict[int, np.ndarray] = {}
        path_map = {0: target_slice_id}
        if next_slice_id is not None:
            path_map[1] = next_slice_id
        for off, sid in path_map.items():
            p = resolve_volume3d_global_he_path(cfg, str(sid))
            if p:
                global_he_by_slice[int(off)] = load_global_he_image(p)
        if bool(vcfg.get("require_global_he", True)) and len(global_he_by_slice) != len(
            sample.get("he_by_slice_offset", {})
        ):
            raise FileNotFoundError("3D mode requires a per-slice global HE image for every loaded slice.")
        if global_he_by_slice:
            sample["global_he_by_slice_offset"] = global_he_by_slice
    else:
        # Ordinary sample names need no tile coordinates or absolute image paths.
        sample_dir = Path(sample["paths"]["sample_dir"])
        mosaic = sample_dir / "HE_global.npy"
        if ccfg.get("global_he_path"):
            global_he_path = str(ccfg["global_he_path"])
        elif mosaic.is_file():
            global_he_path = str(mosaic)
        elif min(sample["he"].shape[:2]) >= round(ccfg["global_um"] / dcfg["mpp"]):
            global_he_path = sample["paths"]["he_path"]
        elif (
            not all(s.lstrip("-").isdigit() for s in sample_dir.name.split("_"))
            or sample_dir.name.count("_") != 1
        ):
            raise ValueError("Global H&E window exceeds this image. Supply a centred HE_global.npy mosaic.")

    fine_tune = cfg["histology"]["finetune_encoder"]
    cache_path = (
        cmi_cache_path(cfg, sample_id, sample, global_he_path) if ccfg.get("cache_enabled", True) else None
    )
    cached = cache_path is not None and cache_path.is_file()
    if not cached or not fine_tune:
        image_encoder = (
            HEEncoderWrapper(
                load_prov_gigapath_tile_encoder(ccfg["hf_model_id"], ccfg["timm_prefix"], str(device)),
                input_size=ccfg["encoder_input_size"],
                normalize_imagenet=ccfg["normalize_imagenet"],
            )
            .to(device)
            .eval()
        )
    if cached:
        features = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not torch.equal(features["cluster_id"], torch.as_tensor(sample["precomputed_cluster_id"])):
            raise ValueError("Cached niches do not match the sample.")
    else:
        features = _compute_cmi(cfg, sample, image_encoder, global_he_path, device, proj_device)
        if cache_path is not None:
            ensure_dir(cache_path.parent)
            torch.save(features, cache_path)
    context_cpu = _cell_context(features, len(morph_np), ccfg["z_proj_dim"])
    I1, I2, I3 = (features[k] for k in ("I1", "I2", "I3"))

    node_cfg = cfg["node_embedding"]
    expr_log_cpu = sample["expr_log"].cpu().float()
    coords_cpu = sample["coords"].cpu().float()
    ps = max(32, round(node_cfg["he_patch_um"] / dcfg["mpp"]))
    ps += ps % 2
    patch_args = dict(
        coords_xy=coords_cpu.numpy(),
        patch_size_px=ps,
        mode="square",
        cell_ids=np.asarray(sample.get("mask_ids", sample["cell_ids"])),
    )
    if volume_3d:
        patches = build_volume3d_he_patches(
            he_by_slice_offset=sample["he_by_slice_offset"],
            mask_by_slice_offset=None,
            node_slice_offset=sample["node_slice_offset"].cpu().numpy(),
            **patch_args,
        )
    else:
        patches = build_cell_he_patches(he=sample["he"], mask=None, **patch_args)
    he_patches_u8 = torch.from_numpy(patches)
    he_emb_cpu = None
    if not fine_tune:
        with torch.no_grad():
            he_emb_cpu = torch.cat(
                [
                    image_encoder(chunk.to(device)).to("cpu", dtype=torch.float16)
                    for chunk in he_patches_u8.split(node_cfg["he_batch_size"])
                ]
            )
        he_patches_u8 = None

    lr_id_all = ea3[:, 2].long().numpy()
    lr_vocab = int(lr_id_all.max()) + 1 if lr_id_all.size else 1

    node_pack = {
        "context_cpu": context_cpu,
        "global_he_path": global_he_path if context_cpu is not None else "",
        "use_node_embed": True,
        "expr_log_cpu": expr_log_cpu,
        "coords_cpu": coords_cpu,
        "he_patches_u8": he_patches_u8,
        "he_emb_cpu": he_emb_cpu,
        "morph_feat_cpu": morph_feat_cpu,
        "morph_dim": int(morph_feat_cpu.size(1)),
        "gene_dim": int(expr_log_cpu.size(1)),
        "N": int(expr_log_cpu.size(0)),
        # --- needed for periodic CMI recomputation (sync HE encoder weights) ---
        "sample": sample,
        "sample_id": sample_id,
        "volume_3d": volume_3d,
    }

    return sample, sample_id, node_pack, ei, ea3, I1, I2, I3, lr_vocab


def train_and_infer_one_run(
    cfg: dict[str, Any],
    run_seed: int,
    node_pack: dict[str, Any],
    ei_cpu: torch.Tensor,
    ea3_cpu: torch.Tensor,
    I1_cpu: torch.Tensor,
    I2_cpu: torch.Tensor,
    I3_cpu: torch.Tensor,
    lr_vocab: int,
    device: torch.device,
):
    set_seed(run_seed)

    mcfg = cfg["model"]
    tcfg = cfg["train"]
    scfg = cfg.get("ssl", {})

    # Needed by periodic CMI recomputation

    proj_device = str(cfg.get("proj_device", "cpu"))
    sample: dict[str, Any] = node_pack.get("sample", None)
    if sample is None:
        raise RuntimeError(
            "node_pack['sample'] is missing. Ensure build_graph_and_features() attaches the sample dict to node_pack "
            "so train-time CMI recomputation can access it."
        )

    # Node feature encoder (HE+ST) - OPTIONAL

    node_cfg = cfg.get("node_embedding", {})
    fine_tune = cfg.get("histology", {}).get("finetune_encoder", False)
    use_node_embed = bool(node_pack.get("use_node_embed", False))

    expr_log_cpu: torch.Tensor = node_pack["expr_log_cpu"]
    coords_cpu: torch.Tensor = node_pack["coords_cpu"]
    he_patches_u8: torch.Tensor | None = node_pack.get("he_patches_u8", None)
    he_emb_cpu: torch.Tensor | None = node_pack.get("he_emb_cpu", None)

    add_coords = bool(mcfg.get("add_coords", False))
    st_batch_size = int(node_cfg.get("st_batch_size", 256))

    node_encoder: NodeFeatureEncoder | None = None

    if use_node_embed:
        node_encoder = NodeFeatureEncoder(
            gene_dim=int(node_pack["gene_dim"]),
            st_hidden=int(node_cfg.get("st_hidden", 256)),
            st_out_dim=int(node_cfg.get("st_out_dim", 128)),
            st_num_layers=int(node_cfg.get("st_num_layers", 2)),
            st_dropout=float(node_cfg.get("st_dropout", 0.1)),
            he_hf_model_id=str(node_cfg["hf_model_id"]),
            he_timm_prefix=str(node_cfg.get("timm_prefix", "hf-hub:")),
            he_input_size=int(node_cfg.get("encoder_input_size", 224)),
            he_out_dim=int(node_cfg["enc_out_dim"]),
            he_patch_size_px=cfg_get_int(node_cfg, "he_patch_size_px", 100),
            he_batch_size=int(node_cfg.get("he_batch_size", 64)),
            he_finetune=fine_tune,
            he_normalize_imagenet=bool(node_cfg.get("normalize_imagenet", True)),
            precompute_he_if_frozen=bool(node_cfg.get("precompute_he_embedding_if_frozen", True)),
            device=device,
        ).to(device)

        if fine_tune and (he_patches_u8 is None or he_emb_cpu is not None):
            raise RuntimeError("Fine-tuning requires live image patches, not precomputed embeddings.")

        node_in_dim = (
            int(node_cfg["enc_out_dim"])
            + int(node_pack.get("morph_dim", 0))
            + int(node_cfg.get("st_out_dim", 128))
        )
        if add_coords:
            node_in_dim += 2
    else:
        x_cpu = torch.cat([expr_log_cpu, node_pack["morph_feat_cpu"]], dim=1)
        if add_coords:
            x_cpu = torch.cat([x_cpu, coords_cpu], dim=1)
        node_in_dim = int(x_cpu.size(1))

    # Graph encoder/decoder

    context_cpu = node_pack.get("context_cpu")
    context = tuple(a.to(device, non_blocking=True) for a in context_cpu) if context_cpu is not None else None
    encoder = EdgeAwareEncoder(
        context_dim=context_cpu[0].shape[1] if context_cpu is not None else 0,
        in_dim=node_in_dim,
        hidden_dim=int(mcfg["hidden_dim"]),
        out_dim=int(mcfg["out_dim"]),
        num_layers=int(mcfg["num_layers"]),
        heads=int(mcfg["num_heads"]),
        lr_vocab=lr_vocab,
        lr_embed_dim=int(mcfg.get("lr_embed_dim", 32)),
        edge_mlp_hidden=int(mcfg.get("edge_mlp_hidden", 64)),
        edge_bias_dim=int(mcfg.get("edge_bias_dim", 32)),
        dropout=float(mcfg.get("dropout", 0.2)),
    ).to(device)

    decoder = EdgeDecoder(
        node_dim=int(mcfg["out_dim"]),
        lr_vocab=lr_vocab,
        lr_embed_dim=int(scfg.get("dec_lr_embed_dim", mcfg.get("lr_embed_dim", 32))),
        hidden=int(scfg.get("dec_hidden", 128)),
        dropout=float(scfg.get("dec_dropout", mcfg.get("dropout", 0.2))),
        use_coexpr=bool(scfg.get("dec_use_coexpr", False)),
        use_cmi=bool(scfg.get("dec_use_cmi", False)),
    ).to(device)

    # Optimizer (include node_encoder modules)

    params = list(encoder.parameters()) + list(decoder.parameters())
    if node_encoder is not None:
        params += list(node_encoder.st_mlp.parameters())
        if fine_tune:
            params.extend(p for p in node_encoder.he_encoder.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(
        params,
        lr=float(tcfg.get("lr", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        foreach=False if fine_tune else None,
    )

    dist_sigma = float(mcfg.get("dist_sigma", 120.0))
    coexpr_log1p = bool(mcfg.get("coexpr_log1p", True))
    coexpr_scale = float(mcfg.get("coexpr_scale", 10.0))

    temperature = float(mcfg.get("temperature", 1.0))
    temperature = max(temperature, 1e-6)

    ei_full = ei_cpu.to(device, non_blocking=True)
    ea3_full = ea3_cpu.to(device, non_blocking=True)
    I1_full = I1_cpu.to(device, non_blocking=True).float()
    I2_full = I2_cpu.to(device, non_blocking=True).float()
    I3_full = I3_cpu.to(device, non_blocking=True).float()

    E_full = int(ei_full.size(1))

    # SSL config (masked-edge + rank + consistency)

    epochs = int(tcfg.get("epochs", 400))
    print_every = int(tcfg.get("print_every", 25))
    grad_clip = float(tcfg.get("grad_clip", 5.0))

    num_mask_edges = int(scfg.get("num_mask_edges", max(512, min(2048, E_full // 20))))
    beta_rank = float(scfg.get("beta_rank", 0.0))
    gamma_cons = float(scfg.get("gamma_cons", 0.0))
    num_rank_pairs = int(scfg.get("num_rank_pairs", 1024))
    mask_weight = float(scfg.get("mask_weight", 1.0))
    train_edge_threshold = int(scfg.get("train_edge_threshold", 0))

    # MSE and ranking share the same full-graph targets, indexed after masking.
    target_full = build_cmi_target(I1_full, I2_full, I3_full)

    @torch.no_grad()
    def _recompute_cmi_with_synced_encoder():
        fresh = _compute_cmi(
            cfg,
            sample,
            node_encoder.he_encoder,
            node_pack["global_he_path"],
            device,
            proj_device,
        )
        terms = tuple(fresh[k].to(device, dtype=torch.float32) for k in ("I1", "I2", "I3"))
        return terms, _cell_context(fresh, node_pack["N"], cfg["cmi"]["z_proj_dim"])

    def compute_node_x() -> torch.Tensor:
        if node_encoder is None:
            return x_cpu.to(device, non_blocking=True)
        return node_encoder(
            expr_log_cpu=expr_log_cpu,
            coords_cpu=coords_cpu,
            add_coords=add_coords,
            he_patches_u8=he_patches_u8,
            he_emb_cpu=he_emb_cpu,
            morph_feat_cpu=node_pack.get("morph_feat_cpu", None),
            st_batch_size=st_batch_size,
        )

    # Train

    encoder.train()
    decoder.train()
    if node_encoder is not None:
        node_encoder.train()

    sync_cmi = node_encoder is not None and node_encoder.he_finetune
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)

        x_ep = compute_node_x()

        if train_edge_threshold > 0 and E_full > train_edge_threshold:
            # A repeated copy of the same edge must not act as its own neighbour.
            kept = torch.randperm(E_full, device=device)[:train_edge_threshold]
            if ep == 1:
                print(
                    f"[stage] train: sampling {train_edge_threshold} / {E_full} edges per epoch to cap memory"
                )
        else:
            kept = _retained_indices(E_full, num_mask_edges, device)

        ei_m = ei_full[:, kept]
        keep_target = target_full[kept]
        ea_m = encoder.compose_edge_attr6(ea3_full[kept], I1_full[kept], I2_full[kept], I3_full[kept])
        z, _ = encoder(
            x_ep, ei_m, ea_m, dist_sigma, coexpr_log1p, coexpr_scale, temperature, False, context=context
        )
        L_mask = mask_weight * _retained_mse(
            decoder,
            z,
            ei_m,
            ea_m,
            keep_target,
            int(scfg.get("dec_chunk_size", 200000)),
            detach_encoder=bool(scfg.get("mask_detach_encoder", False)),
        )

        # Targets must follow the exact retained edge order, including capped graphs.
        L_rank = torch.zeros((), device=device)
        rank_count = 0
        if beta_rank > 0 and num_rank_pairs > 0:
            pos_idx, neg_idx = sample_rank_pairs_same_src(ei_m, keep_target, num_rank_pairs, device=device)
            if pos_idx is not None and neg_idx is not None and pos_idx.numel() > 0:
                rank_count = pos_idx.numel()
                pred_pos = decoder(z, ei_m[:, pos_idx], ea_m[pos_idx])
                pred_neg = decoder(z, ei_m[:, neg_idx], ea_m[neg_idx])
                L_rank = bpr_ranking_loss(pred_pos, pred_neg)

        # consistency loss
        L_cons = torch.tensor(0.0, device=device)
        if gamma_cons > 0:
            # Consistency loss can be very memory-hungry because it requires a SECOND encoder forward.
            # On very large graphs (E huge), we skip it by default to avoid CUDA OOM.
            cons_edge_threshold = int(scfg.get("cons_edge_threshold", 300000))
            if E_full > cons_edge_threshold:
                L_cons = torch.tensor(0.0, device=device)
            else:
                # Consistency is computed on a small sampled subset of edges (decoder side), but encoder still needs graph-2.
                cons_num = int(scfg.get("cons_num_edges", 8192))

                # sample from kept edges in graph-1
                E_keep = int(ei_m.size(1))
                if E_keep > 0 and cons_num > 0:
                    k1 = min(cons_num, E_keep)
                    idx1 = torch.randint(0, E_keep, (k1,), device=device)
                    logit1 = decoder(z, ei_m[:, idx1], ea_m[idx1])
                    mean1 = torch.sigmoid(logit1).mean()
                else:
                    mean1 = torch.zeros((), device=device)

                # graph-2 (different masked edges)
                keep_mask2 = _retained_indices(E_full, num_mask_edges, device)
                ei_m2 = ei_full[:, keep_mask2]
                ea_m2 = encoder.compose_edge_attr6(
                    ea3_full[keep_mask2],
                    I1_full[keep_mask2],
                    I2_full[keep_mask2],
                    I3_full[keep_mask2],
                )
                z2, _ = encoder(
                    x_ep,
                    ei_m2,
                    ea_m2,
                    dist_sigma,
                    coexpr_log1p,
                    coexpr_scale,
                    temperature,
                    False,
                    context=context,
                )

                E_keep2 = int(ei_m2.size(1))
                if E_keep2 > 0 and cons_num > 0:
                    k2 = min(cons_num, E_keep2)
                    idx2 = torch.randint(0, E_keep2, (k2,), device=device)
                    logit2 = decoder(z2, ei_m2[:, idx2], ea_m2[idx2])
                    mean2 = torch.sigmoid(logit2).mean()
                else:
                    mean2 = torch.zeros((), device=device)

                L_cons = (mean1 - mean2).pow(2)

        loss = L_mask + beta_rank * L_rank + gamma_cons * L_cons

        loss.backward()
        log_epoch = ep == 1 or ep == epochs or (ep % print_every) == 0
        if log_epoch:
            norms = [p.grad.detach().norm() for p in encoder.parameters() if p.grad is not None]
            encoder_grad = torch.stack(norms).norm().item() if norms else 0.0
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)

        opt.step()

        # Refresh after the update, including a partial last interval before inference.
        if sync_cmi and (ep % 10 == 0 or ep == epochs):
            opt.zero_grad(set_to_none=True)
            print(f"[stage] Refreshing CMI after epoch {ep}")
            (I1_full, I2_full, I3_full), context_cpu = _recompute_cmi_with_synced_encoder()
            context = tuple(a.to(device, non_blocking=True) for a in context_cpu)
            target_full = build_cmi_target(I1_full, I2_full, I3_full)

        if log_epoch:
            print(
                f"  [run seed={run_seed}] ep={ep:4d}/{epochs} "
                f"loss={loss.item():.6f} retained={kept.numel()} rank_pairs={rank_count} "
                f"mse_weighted={L_mask.item():.6f} rank={L_rank.item():.6f} cons={L_cons.item():.6f} "
                f"encoder_grad={encoder_grad:.6g} "
                f"tau={temperature:g} {gpu_mem_str()}"
            )

    # Infer strength with final (UPDATED) params
    # strength = pre-softmax attn logit (e_ij), averaged over heads

    encoder.eval()
    decoder.eval()
    if node_encoder is not None:
        node_encoder.eval()

    with torch.no_grad():
        x_eval = compute_node_x()

        # Inference (can OOM on GPU when E is huge). We automatically fall back to CPU eval.

        eval_force_cpu = bool(scfg.get("eval_force_cpu", True))
        eval_edge_threshold = int(scfg.get("eval_edge_threshold", 400000))
        use_cpu_eval = eval_force_cpu or (ei_full.size(1) >= eval_edge_threshold)

        if use_cpu_eval:
            enc_dev = next(encoder.parameters()).device
            dec_dev = next(decoder.parameters()).device
            encoder_cpu = encoder.to("cpu")
            decoder_cpu = decoder.to("cpu")

            x_eval_cpu = x_eval.detach().to("cpu")
            ei_full_cpu = ei_full.detach().to("cpu")
            ea3_full_cpu = ea3_full.detach().to("cpu")
            I1_cpu = I1_full.detach().to("cpu")
            I2_cpu = I2_full.detach().to("cpu")
            I3_cpu = I3_full.detach().to("cpu")

            ea6_full_cpu = encoder_cpu.compose_edge_attr6(ea3_full_cpu, I1_cpu, I2_cpu, I3_cpu)

            with torch.no_grad():
                z_full_cpu, e_ij_cpu = encoder_cpu(
                    x_eval_cpu,
                    ei_full_cpu,
                    ea6_full_cpu,
                    dist_sigma,
                    coexpr_log1p,
                    coexpr_scale,
                    temperature,
                    True,
                    context=context_cpu,
                )
                strength = e_ij_cpu.mean(dim=1).to("cpu")  # [E]
                dec_logit = decoder_forward_chunked(
                    decoder_cpu,
                    z_full_cpu,
                    ei_full_cpu,
                    ea6_full_cpu,
                    chunk_size=int(scfg.get("dec_chunk_size", 200000)),
                ).to("cpu")

            # move models back
            encoder = encoder_cpu.to(enc_dev)
            decoder = decoder_cpu.to(dec_dev)
        else:
            ea6_full = encoder.compose_edge_attr6(ea3_full, I1_full, I2_full, I3_full)
            z_full, e_ij = encoder(
                x_eval,
                ei_full,
                ea6_full,
                dist_sigma,
                coexpr_log1p,
                coexpr_scale,
                temperature,
                True,
                context=context,
            )
            strength = e_ij.mean(dim=1)  # Average pre-softmax logits across heads.
            dec_logit = decoder_forward_chunked(
                decoder, z_full, ei_full, ea6_full, chunk_size=int(scfg.get("dec_chunk_size", 200000))
            )

    return (
        {"encoder": encoder, "decoder": decoder, "node_encoder": node_encoder},
        strength.detach().cpu().numpy().astype(np.float32),
        dec_logit.detach().cpu().numpy().astype(np.float32),
    )


# Export (strength + score)


def export_results(
    cfg: dict[str, Any],
    dataset_id: str,
    sample: dict[str, Any],
    sample_id: str,
    ei_cpu: torch.Tensor,
    ea3_cpu: torch.Tensor,
    strength: np.ndarray,  # pre-softmax, unnormalized
    score: np.ndarray,  # minmax_01(strength)
    keep_mask: np.ndarray,  # boolean mask over edges (E,)
    out_root: Path,
    tag: str = "",  # "" (filtered) or "_all" (unfiltered)
):
    """
    Save only two CSVs:
      - edges_with_scores{tag}.csv
      - pred_edges{tag}.csv

    tag=""     -> filtered (use keep_mask passed from caller)
    tag="_all" -> unfiltered full export (caller should pass keep_mask=np.ones(E))
    """
    src = ei_cpu[0].numpy().astype(np.int64)
    dst = ei_cpu[1].numpy().astype(np.int64)
    ea = ea3_cpu.numpy().astype(np.float32)

    dist = ea[:, 0]
    coexpr = ea[:, 1]
    lr_id = ea[:, 2].astype(np.int64)

    lr_meta = build_lr_meta_map(sample["lr_pairs"]["pairs_kept"])
    cell_ids = sample.get("cell_ids", None)
    if cell_ids is None:
        cell_ids = [str(i) for i in range(int(sample["coords"].shape[0]))]
    edge_src_slice_offset = sample.get(
        "edge_src_slice_offset", torch.zeros((ei_cpu.size(1),), dtype=torch.long)
    )
    edge_dst_slice_offset = sample.get(
        "edge_dst_slice_offset", torch.zeros((ei_cpu.size(1),), dtype=torch.long)
    )
    if isinstance(edge_src_slice_offset, torch.Tensor):
        edge_src_slice_offset = edge_src_slice_offset.detach().cpu().numpy().astype(np.int64)
    else:
        edge_src_slice_offset = np.asarray(edge_src_slice_offset, dtype=np.int64)
    if isinstance(edge_dst_slice_offset, torch.Tensor):
        edge_dst_slice_offset = edge_dst_slice_offset.detach().cpu().numpy().astype(np.int64)
    else:
        edge_dst_slice_offset = np.asarray(edge_dst_slice_offset, dtype=np.int64)

    keep_mask = np.asarray(keep_mask, dtype=bool)
    idx_keep = np.where(keep_mask)[0]

    edges_path = out_root / f"edges_with_scores{tag}.csv"
    pred_path = out_root / f"pred_edges{tag}.csv"
    save_full_outputs = bool(cfg.get("output", {}).get("save_full_outputs", True))

    # compact table (only score)
    compact_cols_score = [
        "dataset_id",
        "sample_id",
        "src_cell_id",
        "dst_cell_id",
        "src_slice_offset",
        "dst_slice_offset",
        "ligand",
        "receptor",
        "pathway",
        "mechanism",
        "score",
    ]
    full_cols = [
        "dataset_id",
        "sample_id",
        "src_idx",
        "dst_idx",
        "src_cell_id",
        "dst_cell_id",
        "src_slice_offset",
        "dst_slice_offset",
        "ligand",
        "receptor",
        "pathway",
        "mechanism",
        "distance_px",
        "coexpr",
        "strength",
        "score",
    ]

    if pred_path.exists():
        pred_path.unlink()
    if save_full_outputs and edges_path.exists():
        edges_path.unlink()

    export_chunk_size = int(cfg.get("output", {}).get("export_chunk_size", 500000))
    if idx_keep.size > 0:
        order = idx_keep[np.argsort(-score[idx_keep], kind="mergesort")]
    else:
        order = idx_keep

    wrote_pred = False
    wrote_full = False
    for s in range(0, int(order.size), export_chunk_size):
        ids = order[s : s + export_chunk_size]
        if ids.size == 0:
            continue

        ligands = []
        receptors = []
        pathways = []
        mechanisms = []
        for pid in lr_id[ids].tolist():
            meta = lr_meta.get(int(pid), {"ligand": "", "receptor": "", "pathway": "", "mechanism": ""})
            ligands.append(meta["ligand"])
            receptors.append(meta["receptor"])
            pathways.append(meta["pathway"])
            mechanisms.append(meta["mechanism"])

        src_ids = src[ids]
        dst_ids = dst[ids]
        chunk = pd.DataFrame(
            {
                "dataset_id": dataset_id,
                "sample_id": sample_id,
                "src_idx": src_ids.astype(np.int64, copy=False),
                "dst_idx": dst_ids.astype(np.int64, copy=False),
                "src_cell_id": [str(cell_ids[int(i)]) for i in src_ids.tolist()],
                "dst_cell_id": [str(cell_ids[int(i)]) for i in dst_ids.tolist()],
                "src_slice_offset": edge_src_slice_offset[ids].astype(np.int64, copy=False),
                "dst_slice_offset": edge_dst_slice_offset[ids].astype(np.int64, copy=False),
                "ligand": ligands,
                "receptor": receptors,
                "pathway": pathways,
                "mechanism": mechanisms,
                "distance_px": dist[ids].astype(np.float32, copy=False),
                "coexpr": coexpr[ids].astype(np.float32, copy=False),
                "strength": strength[ids].astype(np.float32, copy=False),
                "score": score[ids].astype(np.float32, copy=False),
            },
            columns=full_cols,
        )

        if save_full_outputs:
            chunk.to_csv(edges_path, index=False, mode="a", header=(not wrote_full))
            wrote_full = True
        chunk[compact_cols_score].to_csv(pred_path, index=False, mode="a", header=(not wrote_pred))
        wrote_pred = True

    if not wrote_pred:
        pd.DataFrame(columns=compact_cols_score).to_csv(pred_path, index=False)
    if save_full_outputs and not wrote_full:
        pd.DataFrame(columns=full_cols).to_csv(edges_path, index=False)

    if save_full_outputs:
        print(f"[export{tag}] kept_edges={len(idx_keep)}  files saved: {edges_path.name}, {pred_path.name}")
    else:
        print(f"[export{tag}] kept_edges={len(idx_keep)}  files saved: {pred_path.name}")


def run_pipeline_for_sample(
    cfg: dict[str, Any],
    *,
    config_path: str,
    device: torch.device,
    proj_device: str,
    dataset_id: str,
    target_slice_id: str | None = None,
    next_slice_id: str | None = None,
    target_pos: int | None = None,
) -> None:
    base_seed = int(cfg.get("seed", 7))
    R = int(cfg.get("R", 1))

    print("[stage] dataset+graph: loading ...")
    sample, sample_id, node_pack, ei_cpu, ea3_cpu, I1_cpu, I2_cpu, I3_cpu, lr_vocab = (
        build_graph_and_features(
            cfg,
            device,
            proj_device,
            target_slice_id=target_slice_id,
            next_slice_id=next_slice_id,
            target_pos=target_pos,
        )
    )

    N = int(node_pack["N"])
    E = int(ea3_cpu.size(0))

    print(f"\n[info] dataset_id={dataset_id}  sample_id={sample_id}  N={N}  E={E}  R={R}")
    print(f"[info] lr_vocab={lr_vocab}")
    print(f"[info] {gpu_mem_str()}")
    save_full_outputs = bool(cfg.get("output", {}).get("save_full_outputs", True))

    ei_np = ei_cpu.numpy().astype(np.int64)
    deg = degree_stats(ei_np, N)
    ea_np = ea3_cpu.numpy().astype(np.float32)
    dist = ea_np[:, 0]
    coexpr = ea_np[:, 1]

    out_base = _sample_output_dir(cfg, sample_id)
    if save_full_outputs:
        export_cfg = config_for_export(cfg)
        (out_base / "runs").mkdir(parents=True, exist_ok=True)
        if "precomputed_cluster_id" in sample:
            pd.DataFrame(
                {
                    "cell_id": sample["cell_ids"],
                    "slice_id": sample.get("node_slice_id", sample_id),
                    "niche_id": sample["precomputed_cluster_id"],
                }
            ).to_csv(out_base / "niche_assignments.csv", index=False)

    strength_runs: list[np.ndarray] = []
    dec_logit_runs: list[np.ndarray] = []
    for r in range(R):
        run_seed = base_seed + 1000 * r
        print(f"\n==== Run {r + 1}/{R} (seed={run_seed}) ====")
        models, strength_r, dec_logit_r = train_and_infer_one_run(
            cfg, run_seed, node_pack, ei_cpu, ea3_cpu, I1_cpu, I2_cpu, I3_cpu, lr_vocab, device
        )
        strength_runs.append(strength_r)
        dec_logit_runs.append(dec_logit_r)

        if save_full_outputs:
            run_dir = out_base / "runs" / f"run_{r:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            np.save(run_dir / "strength.npy", strength_r.astype(np.float32))
            np.save(run_dir / "score.npy", minmax_01(strength_r).astype(np.float32))
            np.save(run_dir / "decoder_logit.npy", dec_logit_r.astype(np.float32))
            if bool(cfg["output"].get("save_model", True)):
                torch.save(
                    {
                        "encoder": models["encoder"].state_dict(),
                        "decoder": models["decoder"].state_dict(),
                        "node_encoder": (
                            models["node_encoder"].state_dict()
                            if models.get("node_encoder", None) is not None
                            else None
                        ),
                        "cfg": export_cfg,
                        "seed": run_seed,
                    },
                    run_dir / "model.pt",
                )
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    strength_runs_np = np.stack(strength_runs, axis=0)
    dec_logit_runs_np = np.stack(dec_logit_runs, axis=0)
    agg = cfg.get("ensemble", {}).get("agg", "mean")
    strength_final = aggregate_strength(strength_runs_np, agg).astype(np.float32)
    score_final = minmax_01(strength_final).astype(np.float32)

    ocfg = cfg["output"]
    use_min_keep = bool(ocfg.get("use_min_keep", False))
    per_run_keep = []
    for r in range(R):
        per_run_keep.append(
            global_topk_mask(
                strength=minmax_01(strength_runs_np[r]),
                keep_top_percent=float(ocfg.get("keep_top_percent", 20.0)),
                min_keep=int(ocfg.get("min_keep", 10)),
                max_keep=int(ocfg.get("max_keep", 2000)),
                use_min_keep=use_min_keep,
            )
        )
    per_run_keep = np.stack(per_run_keep, axis=0)
    presence = per_run_keep.mean(axis=0).astype(np.float32)
    if bool(cfg.get("ensemble", {}).get("use_stability", False)) and R > 1:
        keep_mask = presence >= float(cfg.get("ensemble", {}).get("min_presence_frac", 0.6))
    else:
        keep_mask = global_topk_mask(
            strength=score_final,
            keep_top_percent=float(ocfg.get("keep_top_percent", 20.0)),
            min_keep=int(ocfg.get("min_keep", 10)),
            max_keep=int(ocfg.get("max_keep", 2000)),
            use_min_keep=use_min_keep,
        )

    if save_full_outputs:
        with open(out_base / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(export_cfg, f, ensure_ascii=False, indent=2)

        np.save(out_base / "strength.npy", strength_final.astype(np.float32))
        np.save(out_base / "score.npy", score_final.astype(np.float32))
        np.save(out_base / "presence_frac.npy", presence.astype(np.float32))
        np.save(
            out_base / "decoder_logit_ensemble.npy",
            aggregate_strength(dec_logit_runs_np, agg).astype(np.float32),
        )

    diag = {
        "dataset_id": dataset_id,
        "sample_id": sample_id,
        "target_slice_id": sample.get("target_slice_id", sample_id),
        "next_slice_id": sample.get("next_slice_id", None),
        "N": N,
        "E": int(ea_np.shape[0]),
        "degree": deg,
        "edge_stats": {
            "distance_px": np_stats(dist, "distance_px"),
            "coexpr": np_stats(coexpr, "coexpr"),
            "strength": np_stats(strength_final, "strength"),
            "score": np_stats(score_final, "score"),
        },
        "config_path": Path(config_path).name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if save_full_outputs:
        with open(out_base / "diagnostics.json", "w", encoding="utf-8") as f:
            json.dump(diag, f, ensure_ascii=False, indent=2)

    export_results(
        cfg,
        dataset_id,
        sample,
        sample_id,
        ei_cpu,
        ea3_cpu,
        strength_final,
        score_final,
        keep_mask,
        out_base,
        tag="",
    )
    export_results(
        cfg,
        dataset_id,
        sample,
        sample_id,
        ei_cpu,
        ea3_cpu,
        strength_final,
        score_final,
        np.ones((ei_cpu.size(1),), dtype=bool),
        out_base,
        tag="_all",
    )

    if sample.get("is_virtual_cells"):
        membership = []
        sources = (("virtual_cell_info_current", 0), ("virtual_cell_info_next", 1))
        if "virtual_cell_info" in sample:
            sources = (("virtual_cell_info", None),)
        for key, offset in sources:
            if key in sample:
                info = sample[key]
                members = pd.DataFrame({name: info[name] for name in ("cell_id", "meta_cell_id")})
                if offset is not None:
                    members["slice_offset"] = offset
                membership.append(members)
        pd.concat(membership, ignore_index=True).to_csv(out_base / "meta_cell_membership.csv", index=False)

    print("\n[done]")
    print("out_dir:", str(out_base))


# Main


def main(*, default_config: Path | None = None):
    import argparse

    parser = argparse.ArgumentParser(description="Run HARMONIC")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Experiment YAML file",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg.get("device", "cuda"))
    proj_device = str(cfg.get("proj_device", "cpu"))
    dataset_id = infer_dataset_id_from_root(cfg["dataset"]["root"])

    if is_volume_3d_enabled(cfg):
        slice_ids = get_volume3d_slice_ids(cfg)
        if len(slice_ids) == 0:
            raise ValueError("volume_3d.enabled=true but volume_3d.slice_ids is empty.")
        for i, sid in enumerate(slice_ids):
            next_sid = slice_ids[i + 1] if (i + 1) < len(slice_ids) else None
            print(
                f"\n========== 3D target slice {i + 1}/{len(slice_ids)}: current={sid} next={next_sid} =========="
            )
            run_pipeline_for_sample(
                cfg,
                config_path=args.config,
                device=device,
                proj_device=proj_device,
                dataset_id=dataset_id,
                target_slice_id=sid,
                next_slice_id=next_sid,
                target_pos=i,
            )
    else:
        run_pipeline_for_sample(
            cfg,
            config_path=args.config,
            device=device,
            proj_device=proj_device,
            dataset_id=dataset_id,
        )
