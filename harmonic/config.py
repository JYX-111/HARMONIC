"""HARMONIC experiment defaults and YAML configuration loading."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import yaml

_DEFAULTS = {
    "seed": 7,
    "device": "auto",
    "proj_device": "cpu",
    "R": 1,
    "dataset": {
        "root": "../data",
        "sample_id": "example",
        "lr_pairs_path": None,
        "mpp": 0.5,
        "neighborhood_um": 300.0,
        "active_percentile": 98,
        "quantile_norm": True,
        "cache_graph": True,
    },
    "histology": {
        "local_um": 250.0,
        "global_um": 1000.0,
        "finetune_encoder": False,
    },
    "node_embedding": {
        "he_patch_um": 40.0,
        "he_batch_size": 128,
        "st_hidden": 256,
        "st_out_dim": 128,
        "st_num_layers": 2,
        "st_dropout": 0.1,
        "st_batch_size": 256,
    },
    "cmi": {
        "cache_enabled": True,
        "global_he_path": None,
        "tile_size_px": None,
        "global_center_fallback": "repeat",
        "node_patch_um": 80.0,
        "z_proj_dim": 16,
        "h_proj_dim": 16,
        "shrinkage": 0.001,
        "local_global_ridge": 0.001,
        "min_edges_per_lr": 20,
        "cluster_knn": 20,
        "cluster_max_edge_dist_px": 120.0,
        "expr_pca_dim": 16,
        "modality_weights": [1.0, 1.0, 1.0],
        "patch_batch_size": 64,
        "patch_max_batch_mb": 256.0,
    },
    "model": {
        "hidden_dim": 256,
        "out_dim": 128,
        "num_layers": 2,
        "num_heads": 4,
        "lr_embed_dim": 32,
        "edge_mlp_hidden": 64,
        "edge_bias_dim": 32,
        "dropout": 0.2,
        "add_coords": False,
        "dist_sigma": 120.0,
        "coexpr_log1p": True,
        "coexpr_scale": 10.0,
        "temperature": 1.0,
    },
    "train": {
        "epochs": 400,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "grad_clip": 5.0,
        "print_every": 25,
    },
    "ssl": {
        "mask_weight": 10.0,
        "beta_rank": 0.1,
        "gamma_cons": 10.0,
        "num_mask_edges": 2048,
        "num_rank_pairs": 1024,
        "cons_num_edges": 8192,
        "train_edge_threshold": 500000,
        "cons_edge_threshold": 300000,
        "eval_force_cpu": True,
        "eval_edge_threshold": 400000,
        "dec_chunk_size": 50000,
        "dec_hidden": 128,
        "dec_dropout": 0.2,
        "dec_lr_embed_dim": 32,
        "dec_use_coexpr": False,
        "dec_use_cmi": False,
        "mask_detach_encoder": False,
    },
    "ensemble": {"agg": "mean", "use_stability": False, "min_presence_frac": 0.6},
    "volume_3d": {
        "enabled": False,
        "slice_ids": [],
        "interslice_um": 100.0,
        "include_intra_slice_edges": True,
        "include_inter_slice_edges": True,
        "use_z_in_clustering": True,
        "global_he_filename": "HE_global.npy",
        "require_global_he": True,
    },
    "cell_aggregation": {"enabled": False, "cells_per_virtual_cell": 10},
    "output": {
        "out_dir": "../outputs",
        "keep_top_percent": 20.0,
        "save_full_outputs": False,
        "save_model": True,
        "min_keep": 1,
        "max_keep": 1000000000,
        "use_min_keep": False,
    },
}

_IMAGE_ENCODER = {
    "hf_model_id": "prov-gigapath/prov-gigapath",
    "timm_prefix": "hf-hub:",
    "encoder_input_size": 224,
    "normalize_imagenet": True,
    "enc_out_dim": 1536,
}

_PATH_OPTIONS = (
    ("dataset", "root"),
    ("dataset", "lr_pairs_path"),
    ("output", "out_dir"),
    ("cmi", "global_he_path"),
)


def config_for_export(cfg: dict) -> dict:
    """Keep experiment settings in checkpoints without local filesystem paths."""
    settings = deepcopy(cfg)
    for section, key in _PATH_OPTIONS:
        settings[section].pop(key, None)
    return settings


def _merge(settings, overrides, prefix=""):
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected a YAML mapping for {prefix.rstrip('.') or 'configuration'}")
    for key, value in overrides.items():
        # Older configuration files explicitly enabled the mandatory mask.
        if prefix == "histology." and key == "exclude_target_cell":
            if value is not True:
                raise ValueError(
                    "Local H&E crops always exclude the receiver. Remove histology.exclude_target_cell."
                )
            continue
        if key not in settings:
            raise ValueError(f"Unknown configuration option: {prefix}{key}")
        if isinstance(settings[key], dict):
            _merge(settings[key], value, f"{prefix}{key}.")
        elif isinstance(settings[key], bool) and not isinstance(value, bool):
            raise ValueError(f"Expected true or false for {prefix}{key}")
        else:
            settings[key] = value


def load_config(path: str | Path) -> dict:
    """Expand one experiment file without depending on the working directory."""
    path = Path(path).expanduser().resolve()
    cfg = deepcopy(_DEFAULTS)
    _merge(cfg, yaml.safe_load(path.read_text(encoding="utf-8")))

    dataset = cfg["dataset"]
    if not isinstance(dataset["sample_id"], str) or not dataset["sample_id"].strip():
        raise ValueError('Use a quoted directory name for dataset.sample_id, for example "2_3".')
    if dataset["mpp"] <= 0 or dataset["neighborhood_um"] <= 0:
        raise ValueError("dataset.mpp and dataset.neighborhood_um must be positive.")
    size = cfg["cell_aggregation"]["cells_per_virtual_cell"]
    if type(size) is not int or size < 1:
        raise ValueError("cell_aggregation.cells_per_virtual_cell must be a positive integer.")
    if not 0 < cfg["histology"]["local_um"] <= cfg["histology"]["global_um"]:
        raise ValueError("The H&E windows must satisfy 0 < local_um <= global_um.")

    for section, key in _PATH_OPTIONS:
        value = cfg[section][key]
        if value is not None:
            cfg[section][key] = str((path.parent / Path(value).expanduser()).resolve())
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # Both image branches use the same representation and distinct crop sizes.
    histology = cfg["histology"]
    cfg["node_embedding"].update(_IMAGE_ENCODER)
    cfg["node_embedding"]["enabled"] = True
    cfg["node_embedding"]["precompute_he_embedding_if_frozen"] = not histology["finetune_encoder"]
    cfg["cmi"].update(_IMAGE_ENCODER)
    for key in ("local_um", "global_um"):
        cfg["cmi"][key] = histology[key]
    return cfg
