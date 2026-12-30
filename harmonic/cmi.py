"""Three-term conditional mutual information features for graph edges.

The module implements the three CMI terms shown in Fig. 1d as statistical
dependency features for graph learning.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .histology import (
    HEEncoderWrapper,
    LocalReceiverMask,
    compute_z_only_allcells,
    compute_z_only_allcells_multi,
    load_global_he_image,
    orthogonalize_local_by_global,
    stitch_global_he_grid,
)
from .niches import build_small_spatial_clusters


def build_lr_map(gene_names: list[str], pairs_kept: list[dict[str, Any]]) -> dict[int, dict[str, list[int]]]:
    name_to_idx = {str(g): i for i, g in enumerate(gene_names)}
    out: dict[int, dict[str, list[int]]] = {}
    for d in pairs_kept:
        pid = int(d["pair_id"])
        lig_parts = [name_to_idx[str(x)] for x in d["ligand_parts"]]
        rec_parts = [name_to_idx[str(x)] for x in d["receptor_parts"]]
        out[pid] = {"lig_idx": lig_parts, "rec_idx": rec_parts}
    return out


def _shrink_cov(cov: np.ndarray, lam: float) -> np.ndarray:
    D = cov.shape[0]
    tr = float(np.trace(cov))
    scale = tr / max(D, 1)
    return (1.0 - lam) * cov + lam * (scale * np.eye(D, dtype=cov.dtype))


def _fit_gaussian_from_weighted_moments(
    sum_w: float, sum_wx: np.ndarray, sum_wxx: np.ndarray, shrinkage: float
) -> tuple[np.ndarray, np.ndarray]:
    mu = sum_wx / max(sum_w, 1e-12)
    M2 = sum_wxx / max(sum_w, 1e-12)
    cov = M2 - np.outer(mu, mu)
    cov = _shrink_cov(cov, lam=shrinkage)
    cov = cov + 1e-6 * np.eye(cov.shape[0], dtype=cov.dtype)
    return mu.astype(np.float64), cov.astype(np.float64)


def _chol_inv_logdet(cov: np.ndarray) -> tuple[np.ndarray, float]:
    L = np.linalg.cholesky(cov)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L) + 1e-12)))
    inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(cov.shape[0], dtype=cov.dtype)))
    return inv, logdet


def _cond_params(mu: np.ndarray, cov: np.ndarray, idx_u: np.ndarray, idx_v: np.ndarray):
    mu_u = mu[idx_u]
    mu_v = mu[idx_v]

    Suu = cov[np.ix_(idx_u, idx_u)]
    Suv = cov[np.ix_(idx_u, idx_v)]
    Svv = cov[np.ix_(idx_v, idx_v)]

    inv_v, _ = _chol_inv_logdet(Svv)
    A = Suv @ inv_v
    cov_cond = Suu - A @ Suv.T
    cov_cond = cov_cond + 1e-6 * np.eye(cov_cond.shape[0], dtype=cov_cond.dtype)
    inv_cond, logdet_cond = _chol_inv_logdet(cov_cond)
    return mu_u, mu_v, A, inv_cond, logdet_cond


class CMIGraphBuilder(nn.Module):
    """
    forward(sample_dict) -> {"graph": Graph, "debug": ...}
    """

    def __init__(
        self,
        he_encoder: HEEncoderWrapper,
        enc_out_dim: int,
        extra_he_dim: int = 0,
        device: str = "cuda",
        proj_device: str = "cpu",
        z_proj_dim: int = 16,
        h_proj_dim: int = 16,
        shrinkage: float = 1e-3,
        local_global_ridge: float = 1e-3,
        min_edges_per_lr: int = 20,
        return_debug: bool = True,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.proj_device = torch.device(proj_device)

        self.he_encoder = he_encoder.to(self.device)

        self.shrinkage = float(shrinkage)
        self.local_global_ridge = float(local_global_ridge)
        self.min_edges_per_lr = int(min_edges_per_lr)
        self.return_debug = bool(return_debug)

        # Reuse identical projections on every refresh without resetting training RNGs.
        in_dim_total = int(enc_out_dim) + int(extra_he_dim)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            self.z_proj = nn.Linear(in_dim_total, int(z_proj_dim), bias=False).to(self.proj_device)
            self.h_proj = nn.Linear(in_dim_total, int(h_proj_dim), bias=False).to(self.proj_device)
        for p in self.z_proj.parameters():
            p.requires_grad_(False)
        for p in self.h_proj.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _np(x: torch.Tensor) -> np.ndarray:
        return x.detach().cpu().numpy()

    def forward(
        self,
        sample: dict[str, Any],
        # clustering params
        cluster_target: int = 15,
        cluster_max: int = 25,
        cluster_knn: int = 20,
        cluster_max_edge_dist_px: float = 120.0,
        # Number of candidate niches for multimodal k-means.
        cluster_k_min: int = 4,
        cluster_k_max: int = 8,
        cluster_smooth_iters: int = 2,
        cluster_enforce_connectivity: bool = False,
        cluster_knn_workers: int = 1,
        mpp: float = 0.5,  # micron / pixel
        local_um: float = 250.0,  # local physical window
        global_um: float = 1000.0,  # global physical window
        # Separate morphology field. The local tissue window uses local_um.
        node_patch_um: float = 80.0,
        tile_size_px: int | None = None,  # HE tile size (e.g. 512)
        global_center_fallback: str = "repeat",
        global_he_path: str | None = None,
        # explicit pixel overrides (highest priority)
        local_patch_size_px: int | None = None,
        global_patch_size_px: int | None = None,
        node_patch_size_px: int | None = None,
        patch_batch_size: int = 64,
        patch_max_batch_mb: float = 256.0,
        # encoder params
        amp: bool = True,
        expr_pca_dim: int = 16,
        modality_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        exclude_target_cell: bool = True,
    ) -> dict[str, Any]:

        he = sample["he"]  # np [H,W,3]
        he_by_slice = sample.get("he_by_slice_offset", None)
        node_slice_offset_t = sample.get("node_slice_offset", None)
        global_he_by_slice = sample.get("global_he_by_slice_offset", None)
        coords_cpu_t = sample["coords"]  # [N,2]
        expr_log_cpu_t = sample["expr_log"]  # [N,G]
        edge_index_cpu_t = sample["edge_index"]
        edge_attr_cpu_t = sample["edge_attr"]
        gene_names = sample["gene_names"]
        pairs_kept = sample["lr_pairs"]["pairs_kept"]

        N = coords_cpu_t.shape[0]
        E = edge_index_cpu_t.shape[1]

        coords_np = coords_cpu_t.detach().cpu().numpy()
        if isinstance(node_slice_offset_t, torch.Tensor):
            node_slice_offset_np = node_slice_offset_t.detach().cpu().numpy().astype(np.int64)
        elif node_slice_offset_t is not None:
            node_slice_offset_np = np.asarray(node_slice_offset_t, dtype=np.int64).reshape(-1)
        else:
            node_slice_offset_np = np.zeros((N,), dtype=np.int64)

        cluster_id = sample.get("precomputed_cluster_id", None)
        cluster_members = sample.get("precomputed_cluster_members", None)
        if cluster_id is None or cluster_members is None:
            volume = sample.get("volume3d", {})
            coords_z_np = None
            if volume.get("use_z_in_clustering", True) and np.any(node_slice_offset_np != 0):
                coords_z_np = node_slice_offset_np.astype(np.float32) * float(
                    volume.get("interslice_px", 0.0)
                )
            morph = sample.get("morph_feat_cpu", sample.get("morph_feat"))
            if morph is None:
                raise ValueError("Multimodal niche construction requires cell morphology features")
            if isinstance(morph, torch.Tensor):
                morph = morph.detach().cpu().numpy()
            cluster_id, cluster_members = build_small_spatial_clusters(
                coords_np,
                coords_z=coords_z_np,
                expr_features=expr_log_cpu_t.detach().cpu().numpy(),
                morph_features=morph,
                expr_pca_dim=expr_pca_dim,
                modality_weights=modality_weights,
                target_size=cluster_target,
                max_size=cluster_max,
                knn_k=cluster_knn,
                max_edge_dist_px=cluster_max_edge_dist_px,
                k_range=(int(cluster_k_min), int(cluster_k_max)),
                smooth_iters=int(cluster_smooth_iters),
                enforce_connectivity=bool(cluster_enforce_connectivity),
                knn_workers=int(cluster_knn_workers),
            )
        else:
            cluster_id = np.asarray(cluster_id, dtype=np.int64)
            cluster_members = [np.asarray(x, dtype=np.int64) for x in cluster_members]

        # Move heavy tensors to device only after CPU-side clustering is done.
        expr_log = expr_log_cpu_t.to(self.device, non_blocking=True)
        edge_index = edge_index_cpu_t.to(self.device, non_blocking=True).long()
        edge_attr = edge_attr_cpu_t.to(self.device, non_blocking=True).float()

        mpp_f = float(mpp)
        if not math.isfinite(mpp_f) or mpp_f <= 0:
            raise ValueError(f"mpp must be >0, got {mpp_f}")

        tile_ref = he
        if he_by_slice is not None and len(he_by_slice) > 0:
            tile_ref = he_by_slice[int(sorted(he_by_slice.keys())[0])]
        tile_h, tile_w = int(tile_ref.shape[0]), int(tile_ref.shape[1])

        if tile_size_px is not None:
            tile_size_px = int(tile_size_px)
            if tile_size_px != tile_h or tile_size_px != tile_w:
                raise ValueError(
                    f"tile_size_px({tile_size_px}) must match sample['he'] size ({tile_w}x{tile_h})."
                )

        # Each context is an independent receiver-centred crop. The 80-um
        # histological patch remains a separate input to the morphology branch.
        def window_px(um, override, name):
            width = float(um) / mpp_f if override is None else float(override)
            if not math.isfinite(width) or width <= 0:
                raise ValueError(f"{name} must specify a positive finite window")
            px = max(1, int(round(width)))
            return px + px % 2

        lp = window_px(local_um, local_patch_size_px, "local_um")
        gp_req = window_px(global_um, global_patch_size_px, "global_um")
        np_ps = window_px(node_patch_um, node_patch_size_px, "node_patch_um")
        if lp > gp_req:
            raise ValueError(f"Local H&E window ({lp}px) exceeds global window ({gp_req}px)")

        def encode(images, xy, size_px, receiver_mask=None):
            opts = dict(
                coords_xy=xy,
                encoder=self.he_encoder,
                device=self.device,
                receiver_mask=receiver_mask,
                patch_size_px=size_px,
                batch_size=patch_batch_size,
                max_pre_resize_batch_mb=patch_max_batch_mb,
                out_device=str(self.proj_device),
                out_dtype=torch.float16,
                amp=amp,
            )
            if isinstance(images, dict):
                return compute_z_only_allcells_multi(
                    he_by_slice=images, node_slice_offset=node_slice_offset_np, **opts
                )
            return compute_z_only_allcells(he=images, **opts)

        def center_offset(image, tile):
            # The input tile and context mosaic use the same pixel size.
            dh, dw = (a - b for a, b in zip(image.shape[:2], tile.shape[:2]))
            if dh < 0 or dw < 0 or dh % 2 or dw % 2:
                raise ValueError(f"Cannot centre tile {tile.shape[:2]} in H&E mosaic {image.shape[:2]}")
            return dw // 2, dh // 2

        # Resolve the same image and origin for both nested fields, including
        # cells near tile boundaries. Never mix slices for a 3D sample.
        r_for_msg = None
        repeated_origins = []
        context_xy = coords_np.astype(np.float32, copy=True)
        if he_by_slice is not None:
            context_images = dict(he_by_slice)
            context_images.update(global_he_by_slice or {})
            for offset in np.unique(node_slice_offset_np):
                tile = he_by_slice[int(offset)]
                mosaic = context_images[int(offset)]
                context_xy[node_slice_offset_np == offset] += center_offset(mosaic, tile)
        else:
            if global_he_path is not None and str(global_he_path).strip():
                context_images = load_global_he_image(str(global_he_path))
            else:
                directory = sample.get("paths", {}).get("sample_dir")
                if directory is None:
                    raise KeyError("sample['paths']['sample_dir'] is required for global HE stitching.")
                # Include a half-window beyond either edge of the centre tile.
                r_for_msg = int(math.ceil(gp_req / (2 * min(tile_w, tile_h))))
                context_images = stitch_global_he_grid(
                    Path(directory),
                    radius_tiles=r_for_msg,
                    he_filename="HE.npy",
                    center_fallback=str(global_center_fallback),
                    repeated_origins=repeated_origins,
                )
            if gp_req > min(context_images.shape[:2]):
                raise ValueError(f"Global window {gp_req}px exceeds H&E mosaic {context_images.shape[:2]}")
            context_xy += center_offset(context_images, he)

        receiver_mask = None
        if exclude_target_cell:
            multi = he_by_slice is not None
            receiver_mask = LocalReceiverMask(
                sample.get("mask_ids", sample.get("cell_ids")),
                node_slice_offset_np,
                sample.get("mask_by_slice_offset", {}) if multi else {0: sample.get("mask")},
                he_by_slice if multi else {0: he},
                context_images if multi else {0: context_images},
                repeated_origins,
            )

        morph = sample.get("morph_feat_cpu")
        if morph is None:
            morph = sample.get("morph_feat")
        if morph is not None:
            morph = torch.as_tensor(morph)
            if morph.ndim != 2 or morph.shape[0] != N:
                raise ValueError(f"Expected morphology [N,K], got {tuple(morph.shape)}, N={N}")

        def project(embedding, projection):
            # Both morphology keys refer to the same descriptors. Append once.
            if morph is not None and projection.in_features > embedding.shape[1]:
                embedding = torch.cat([embedding, morph.to(embedding)], dim=1)
            if embedding.shape[1] != projection.in_features:
                raise ValueError(
                    f"Expected {projection.in_features} projection inputs, got {embedding.shape[1]}. "
                    "Check enc_out_dim and extra_he_dim."
                )
            return projection(embedding.float())

        h_low = project(encode(he_by_slice if he_by_slice is not None else he, coords_np, np_ps), self.h_proj)
        l_low = project(encode(context_images, context_xy, lp, receiver_mask), self.z_proj)
        if receiver_mask is not None:
            counts = receiver_mask.counts
            print(
                f"[stage] Local H&E: removed receiver in {np.count_nonzero(counts)}/{N} "
                f"patches ({lp} px), masked pixels={counts.sum()}"
            )
        g_low = project(encode(context_images, context_xy, gp_req), self.z_proj)

        l_tilde, ortho_stats = orthogonalize_local_by_global(
            local_feat=l_low,
            global_feat=g_low,
            ridge_lambda=self.local_global_ridge,
        )

        # fused Z used in CMI
        z_low = torch.cat([g_low, l_tilde], dim=1)

        lr_map = build_lr_map(gene_names, pairs_kept)

        src = edge_index[0].long()
        dst = edge_index[1].long()
        lr_id = edge_attr[:, 2].long()

        src_np = self._np(src).astype(np.int64, copy=False)
        dst_np = self._np(dst).astype(np.int64, copy=False)
        lr_np = self._np(lr_id).astype(np.int64, copy=False)
        cluster_id_np = np.asarray(cluster_id, dtype=np.int64)
        src_cluster = cluster_id_np[src_np]
        dst_cluster = cluster_id_np[dst_np]

        # Vectorized equivalent of the old per-edge get_cluster_vec loop:
        # for each LR pair and cluster, compute scalar ligand/receptor mean,
        # variance and cluster size, then gather those statistics per edge.
        n_clusters = int(cluster_id_np.max()) + 1 if cluster_id_np.size else 0
        lr_vocab = int(lr_np.max()) + 1 if lr_np.size else 1
        lig_mean = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        lig_var = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        lig_count = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        rec_mean = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        rec_var = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        rec_count = np.zeros((lr_vocab, n_clusters), dtype=np.float64)
        expr_np = self._np(expr_log).astype(np.float32, copy=False)

        def scalar_expr_np(cell_ids_np: np.ndarray, gene_idx: list[int]) -> np.ndarray:
            if len(gene_idx) == 1:
                return expr_np[cell_ids_np, int(gene_idx[0])].astype(np.float64, copy=False)
            return np.min(expr_np[np.ix_(cell_ids_np, np.asarray(gene_idx, dtype=np.int64))], axis=1).astype(
                np.float64, copy=False
            )

        for c_id, cells in enumerate(cluster_members):
            cells_np = np.asarray(cells, dtype=np.int64)
            if cells_np.size == 0:
                continue
            for pid, pair_info in lr_map.items():
                if pid < 0 or pid >= lr_vocab:
                    continue
                xv = scalar_expr_np(cells_np, pair_info["lig_idx"])
                yv = scalar_expr_np(cells_np, pair_info["rec_idx"])
                ns = int(xv.size)
                nr = int(yv.size)
                if ns > 0:
                    lig_mean[pid, c_id] = float(xv.mean())
                    lig_var[pid, c_id] = float(((xv - lig_mean[pid, c_id]) ** 2).mean()) if ns > 1 else 0.0
                    lig_count[pid, c_id] = float(ns)
                if nr > 0:
                    rec_mean[pid, c_id] = float(yv.mean())
                    rec_var[pid, c_id] = float(((yv - rec_mean[pid, c_id]) ** 2).mean()) if nr > 1 else 0.0
                    rec_count[pid, c_id] = float(nr)

        x_mean = lig_mean[lr_np, src_cluster]
        x_var = lig_var[lr_np, src_cluster]
        y_mean = rec_mean[lr_np, dst_cluster]
        y_var = rec_var[lr_np, dst_cluster]
        weight = lig_count[lr_np, src_cluster] * rec_count[lr_np, dst_cluster]

        # Keep node-level embeddings only. Expanding z/h to [E, D] for tens of
        # millions of edges costs many GB; chunks gather dst embeddings on demand.
        z_node = self._np(z_low).astype(np.float64, copy=False)
        h_node = self._np(h_low).astype(np.float64, copy=False)

        dz = z_node.shape[1]
        dh = h_node.shape[1]

        def accum_joint(edge_ids: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
            """
            Build a per-LR (or global) joint Gaussian by aggregating per-edge Gaussian moments.

            Modes:
              J1: V=[X, Y, Z]          -> I1 = CMI(X;Y | Z)
              J2: V=[X, H, Z]          -> I2 = CMI(X;H | Z)   (H is receiver histology embedding)
              J3: V=[H, Z, X]          -> I3 = CMI(H;Z | X)   (receiver morphology and tissue architecture conditioned on sender ligand)
            """
            if mode == "J1":  # [X,Y,Z]
                D = 2 + dz
            elif mode == "J2":  # [X,H,Z]
                D = 1 + dh + dz
            elif mode == "J3":  # [H,Z,X]
                D = dh + dz + 1
            else:
                raise ValueError(mode)

            edge_ids = np.asarray(edge_ids, dtype=np.int64)
            valid = edge_ids[weight[edge_ids] > 0]
            sum_w = 0.0
            sum_wx = np.zeros((D,), dtype=np.float64)
            sum_wxx = np.zeros((D, D), dtype=np.float64)
            chunk_size = int(os.environ.get("CCC_CMI_MOMENT_CHUNK", "100000"))

            for s in range(0, int(valid.size), chunk_size):
                eidx = valid[s : s + chunk_size]
                w = weight[eidx].astype(np.float64, copy=False)
                z_chunk = z_node[dst_np[eidx]]
                if mode == "J1":
                    m = np.empty((eidx.size, D), dtype=np.float64)
                    m[:, 0] = x_mean[eidx]
                    m[:, 1] = y_mean[eidx]
                    m[:, 2:] = z_chunk
                    diag_add = [(0, x_var[eidx]), (1, y_var[eidx])]

                elif mode == "J2":
                    h_chunk = h_node[dst_np[eidx]]
                    m = np.empty((eidx.size, D), dtype=np.float64)
                    m[:, 0] = x_mean[eidx]
                    m[:, 1 : 1 + dh] = h_chunk
                    m[:, 1 + dh :] = z_chunk
                    diag_add = [(0, x_var[eidx])]

                elif mode == "J3":
                    h_chunk = h_node[dst_np[eidx]]
                    m = np.empty((eidx.size, D), dtype=np.float64)
                    m[:, :dh] = h_chunk
                    m[:, dh : dh + dz] = z_chunk
                    m[:, -1] = x_mean[eidx]
                    diag_add = [(D - 1, x_var[eidx])]

                else:
                    raise ValueError(mode)

                wm = m * w[:, None]
                sum_w += float(w.sum())
                sum_wx += wm.sum(axis=0)
                sum_wxx += wm.T @ m
                for diag_idx, vals in diag_add:
                    sum_wxx[diag_idx, diag_idx] += float(np.dot(w, vals))

            return _fit_gaussian_from_weighted_moments(sum_w, sum_wx, sum_wxx, shrinkage=self.shrinkage)

        # ---- global (all edges) joint gaussians ----
        all_edges = np.arange(E, dtype=np.int64)
        mu1_g, cov1_g = accum_joint(all_edges, "J1")
        mu2_g, cov2_g = accum_joint(all_edges, "J2")
        mu3_g, cov3_g = accum_joint(all_edges, "J3")

        lr_np = self._np(lr_id)
        uniq = np.unique(lr_np).astype(np.int64)

        I1 = np.zeros((E,), dtype=np.float32)
        I2 = np.zeros((E,), dtype=np.float32)
        I3 = np.zeros((E,), dtype=np.float32)

        def avg_logpdf_cond_constV_batch(
            u_mean: np.ndarray,
            u_cov_diag: np.ndarray | None,
            v: np.ndarray,
            mu_u: np.ndarray,
            mu_v: np.ndarray,
            A: np.ndarray,
            inv_cond: np.ndarray,
            logdet_cond: float,
        ) -> np.ndarray:
            """Compute the expected conditional log density for a diagonal or zero covariance."""
            u_mean = np.asarray(u_mean, dtype=np.float64)
            if u_mean.ndim == 1:
                u_mean = u_mean.reshape(-1, 1)
            v = np.asarray(v, dtype=np.float64)
            if v.ndim == 1:
                v = v.reshape(-1, 1)
            du = int(u_mean.shape[1])
            mu_cond = mu_u.reshape(1, -1) + (v - mu_v.reshape(1, -1)) @ A.T
            diff = u_mean - mu_cond
            quad_mean = np.einsum("bi,ij,bj->b", diff, inv_cond, diff, optimize=True)
            if u_cov_diag is None:
                quad_var = 0.0
            else:
                u_cov_diag = np.asarray(u_cov_diag, dtype=np.float64)
                if u_cov_diag.ndim == 1:
                    if du == 1:
                        u_cov_diag = u_cov_diag.reshape(-1, 1)
                    else:
                        u_cov_diag = np.broadcast_to(u_cov_diag.reshape(1, -1), (u_mean.shape[0], du))
                quad_var = u_cov_diag @ np.diag(inv_cond)
            const = -0.5 * (du * math.log(2.0 * math.pi) + float(logdet_cond))
            return const - 0.5 * (quad_mean + quad_var)

        def assign_cmi_for_edges(idx_edges: np.ndarray) -> None:
            """Compute I1..I3 for one LR group in chunks without changing formulas."""
            chunk_size = int(os.environ.get("CCC_CMI_SCORE_CHUNK", "50000"))
            for s in range(0, int(idx_edges.size), chunk_size):
                e = idx_edges[s : s + chunk_size]
                valid = e[weight[e] > 0]
                if valid.size == 0:
                    continue
                z = z_node[dst_np[valid]]
                h = h_node[dst_np[valid]]
                mx = x_mean[valid]
                vx = x_var[valid]
                my = y_mean[valid]
                vy = y_var[valid]

                # ---- I1 ----
                lp_xy = avg_logpdf_cond_constV_batch(
                    np.column_stack([mx, my]),
                    np.column_stack([vx, vy]),
                    z,
                    mu_xy,
                    mu_z,
                    A_xy,
                    inv_xy,
                    logdet_xy,
                )
                lp_x = avg_logpdf_cond_constV_batch(
                    mx,
                    vx,
                    z,
                    mu_x,
                    mu_z2,
                    A_x,
                    inv_x,
                    logdet_x,
                )
                lp_y = avg_logpdf_cond_constV_batch(
                    my,
                    vy,
                    z,
                    mu_y,
                    mu_z3,
                    A_y,
                    inv_y,
                    logdet_y,
                )
                I1[valid] = (lp_xy - lp_x - lp_y).astype(np.float32, copy=False)

                # ---- I2 ----
                lp_XH = avg_logpdf_cond_constV_batch(
                    np.column_stack([mx, h]),
                    np.column_stack([vx, np.zeros((valid.size, dh), dtype=np.float64)]),
                    z,
                    mu_XH,
                    mu_Z,
                    A_XH,
                    inv_XH,
                    logdet_XH,
                )
                lp_Xo = avg_logpdf_cond_constV_batch(
                    mx,
                    vx,
                    z,
                    mu_Xo,
                    mu_Zx,
                    A_Xo,
                    inv_Xo,
                    logdet_Xo,
                )
                lp_Ho = avg_logpdf_cond_constV_batch(
                    h,
                    None,
                    z,
                    mu_Ho,
                    mu_Zh,
                    A_Ho,
                    inv_Ho,
                    logdet_Ho,
                )
                I2[valid] = (lp_XH - lp_Xo - lp_Ho).astype(np.float32, copy=False)

                # ---- I3 (H;Z|X) ----
                v_x = mx.reshape(-1, 1)
                lp_HZ = avg_logpdf_cond_constV_batch(
                    np.column_stack([h, z]),
                    None,
                    v_x,
                    mu_HZ3,
                    mu_X3m,
                    A_HZ3,
                    inv_HZ3,
                    logdet_HZ3,
                )
                lp_H_only = avg_logpdf_cond_constV_batch(
                    h,
                    None,
                    v_x,
                    mu_H3,
                    mu_X3h,
                    A_H3,
                    inv_H3,
                    logdet_H3,
                )
                lp_Z_only = avg_logpdf_cond_constV_batch(
                    z,
                    None,
                    v_x,
                    mu_Z3,
                    mu_X3z,
                    A_Z3,
                    inv_Z3,
                    logdet_Z3,
                )
                I3[valid] = (lp_HZ - lp_H_only - lp_Z_only).astype(np.float32, copy=False)

        for pid in uniq.tolist():
            idx = np.nonzero(lr_np == pid)[0]
            if idx.size < self.min_edges_per_lr:
                mu1, cov1 = mu1_g, cov1_g
                mu2, cov2 = mu2_g, cov2_g
                mu3, cov3 = mu3_g, cov3_g
            else:
                mu1, cov1 = accum_joint(idx, "J1")
                mu2, cov2 = accum_joint(idx, "J2")
                mu3, cov3 = accum_joint(idx, "J3")

            # I1: CMI(X;Y|Z)   V=[X,Y,Z]
            idx_x = np.array([0])
            idx_y = np.array([1])
            idx_z = np.arange(2, 2 + dz)
            idx_xy = np.array([0, 1])

            mu_xy, mu_z, A_xy, inv_xy, logdet_xy = _cond_params(mu1, cov1, idx_xy, idx_z)
            mu_x, mu_z2, A_x, inv_x, logdet_x = _cond_params(mu1, cov1, idx_x, idx_z)
            mu_y, mu_z3, A_y, inv_y, logdet_y = _cond_params(mu1, cov1, idx_y, idx_z)

            # I2: CMI(X;H|Z)   V=[X,H,Z]
            idx_X2 = np.array([0])
            idx_H2 = np.arange(1, 1 + dh)
            idx_Z2 = np.arange(1 + dh, 1 + dh + dz)
            idx_XH2 = np.concatenate([idx_X2, idx_H2])

            mu_XH, mu_Z, A_XH, inv_XH, logdet_XH = _cond_params(mu2, cov2, idx_XH2, idx_Z2)
            mu_Xo, mu_Zx, A_Xo, inv_Xo, logdet_Xo = _cond_params(mu2, cov2, idx_X2, idx_Z2)
            mu_Ho, mu_Zh, A_Ho, inv_Ho, logdet_Ho = _cond_params(mu2, cov2, idx_H2, idx_Z2)

            # I3: CMI(H;Z|X)   V=[H,Z,X]
            idx_H3 = np.arange(0, dh)
            idx_Z3 = np.arange(dh, dh + dz)
            idx_X3 = np.array([dh + dz])
            idx_HZ3 = np.concatenate([idx_H3, idx_Z3])

            mu_HZ3, mu_X3m, A_HZ3, inv_HZ3, logdet_HZ3 = _cond_params(mu3, cov3, idx_HZ3, idx_X3)
            mu_H3, mu_X3h, A_H3, inv_H3, logdet_H3 = _cond_params(mu3, cov3, idx_H3, idx_X3)
            mu_Z3, mu_X3z, A_Z3, inv_Z3, logdet_Z3 = _cond_params(mu3, cov3, idx_Z3, idx_X3)

            assign_cmi_for_edges(idx)
        I1_t = torch.from_numpy(I1.astype(np.float32)).to(self.device)  # [E]
        I2_t = torch.from_numpy(I2.astype(np.float32)).to(self.device)  # [E]
        I3_t = torch.from_numpy(I3.astype(np.float32)).to(self.device)  # [E]

        graph = {"num_nodes": int(N), "edge_index": edge_index, "edge_attr": edge_attr}

        out: dict[str, Any] = {
            "graph": graph,
            "I1": I1_t,
            "I2": I2_t,
            "I3": I3_t,
            # Preserve both receiver-level projections before residualization.
            "local_context": l_low,
            "global_context": g_low,
            "cluster_id": cluster_id,
        }
        if self.return_debug:
            out["debug"] = {
                "cluster_id": cluster_id,
                "cluster_sizes": np.array([len(m) for m in cluster_members], dtype=np.int64),
                "I1": I1,
                "I2": I2,
                "I3": I3,
                "z_low": z_low.detach().cpu(),
                "h_low": h_low.detach().cpu(),
                "g_low": g_low.detach().cpu(),
                "l_low": l_low.detach().cpu(),
                "l_tilde": l_tilde.detach().cpu(),
                "ortho": ortho_stats,
                "z_multiscale": {
                    "mpp": float(mpp_f),
                    "local_um": lp * mpp_f,
                    "exclude_target_cell": exclude_target_cell,
                    "global_um": gp_req * mpp_f,
                    "node_patch_um": np_ps * mpp_f,
                    "node_patch_px": np_ps,
                    "local_px": int(lp),
                    "global_px": int(gp_req),
                    "radius_tiles": int(r_for_msg) if r_for_msg is not None else 0,
                    "tile_size_px": int(tile_w),
                    "center_fallback": str(global_center_fallback),
                },
            }
        return out
