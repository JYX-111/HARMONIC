"""Neural network components and graph-training helpers."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .histology import HEEncoderWrapper, _crop_square_rgb, load_prov_gigapath_tile_encoder


def _receiver_batches(dst: torch.Tensor, num_nodes: int, edge_budget: int):
    """Group receivers of similar degree. Each row contains ALL incoming edges."""
    order = torch.argsort(dst, stable=True)
    degrees = torch.bincount(dst, minlength=num_nodes)
    offsets = degrees.cumsum(0) - degrees
    sizes, receivers = degrees.sort()
    # Transfer the schedule once to avoid synchronizing the GPU per group.
    sizes_cpu = sizes.cpu().numpy()
    start = int(sizes_cpu.searchsorted(1))
    while start < num_nodes:
        stop = int(sizes_cpu.searchsorted(2 * int(sizes_cpu[start])))
        width = int(sizes_cpu[stop - 1])
        rows = max(1, edge_budget // width)
        columns = torch.arange(width, device=dst.device)
        for lo in range(start, stop, rows):
            hi = min(lo + rows, stop)
            nodes = receivers[lo:hi]
            valid = columns[None, :] < sizes[lo:hi, None]
            # Use a safe index for padding and mask it in both attention stages.
            positions = offsets[nodes, None] + torch.where(valid, columns, 0)
            yield nodes, order[positions], valid
        start = stop


class IncomingEdgeAttention(nn.Module):
    """Every LR edge queries all other incoming LR edges at its receiver."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = math.ceil(dim / heads)
        inner = self.heads * self.head_dim
        self.qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.output = nn.Linear(inner, dim, bias=False)

    @staticmethod
    def _attend(q, k, v, valid, offset):
        # True means allowed for PyTorch SDPA. Column IDs distinguish different
        # LR pairs sharing a sender and a receiver. Mask only the query itself.
        keys = torch.arange(k.size(2), device=k.device)
        queries = keys[offset : offset + q.size(2)]
        allowed = valid[:, None, None, :] & (queries[:, None] != keys)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)

    def forward(self, edges: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, degree, _ = edges.shape
        if degree == 1:
            return edges
        # The degree-one bucket is processed separately, so no real query ever
        # has an empty key set. Bound attention workspace even for a hub with
        # more incoming edges than the nominal edge batch size.
        q, k, v = (
            self.qkv(edges).view(batch, degree, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        )
        budget = int(os.environ.get("CCC_EDGE_ATTN_ELEMENTS", "4194304"))
        step = max(1, budget // (batch * self.heads * degree))
        pieces = []
        for offset in range(0, degree, step):
            args = (q[:, :, offset : offset + step], k, v, valid, offset)
            if step < degree and torch.is_grad_enabled():
                # Do not retain all blocks of the attention matrix until backward.
                piece = checkpoint(self._attend, *args, use_reentrant=False)
            else:
                piece = self._attend(*args)
            pieces.append(piece)
        neighbors = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch, degree, -1)
        return edges + self.output(neighbors)


class EdgeAwareAttnLayer(nn.Module):
    """Aggregate sender messages with contextual directed LR edge states."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int,
        lr_vocab: int,
        lr_embed_dim: int = 32,
        edge_mlp_hidden: int = 64,
        edge_bias_dim: int = 32,
        dropout: float = 0.2,
        *,
        endpoint_dim: int = 16,
        context_dim: int = 16,
        refine_edges: bool = False,
    ):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError("out_dim must be divisible by heads")
        self.heads = heads
        self.dk = out_dim // heads
        self.out_dim = out_dim
        self.dropout = float(dropout)
        self.Wq = nn.Linear(in_dim, out_dim, bias=False)
        self.Wk = nn.Linear(in_dim, out_dim, bias=False)
        self.Wv = nn.Linear(in_dim, out_dim, bias=False)

        self.lr_emb = nn.Embedding(lr_vocab, lr_embed_dim)
        # Continuous edge data + LR identity + both initial cell states +
        # receiver-centered local and global architecture, each kept separate.
        fij_dim = 5 + lr_embed_dim + 2 * endpoint_dim + 2 * context_dim
        self.phi = nn.Sequential(
            nn.Linear(fij_dim, edge_mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(edge_mlp_hidden, edge_bias_dim),
            nn.ReLU(inplace=True),
        )
        self.edge_attention = IncomingEdgeAttention(edge_bias_dim, heads) if refine_edges else None
        self.edge_value = nn.Linear(edge_bias_dim, out_dim, bias=False)
        self.wb = nn.Parameter(torch.empty(heads, edge_bias_dim))
        nn.init.xavier_uniform_(self.wb)
        self.proj = nn.Linear(out_dim, out_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr6: torch.Tensor,
        dist_sigma: float,
        coexpr_log1p: bool,
        coexpr_scale: float,
        temperature: float,
        return_logits: bool = False,
        *,
        endpoints: torch.Tensor,
        receiver_features: torch.Tensor,
        batches,
    ):
        n_nodes = x.size(0)
        src = edge_index[0].long()
        q = self.Wq(x).view(n_nodes, self.heads, self.dk)
        k = self.Wk(x).view(n_nodes, self.heads, self.dk)
        v = self.Wv(x).view(n_nodes, self.heads, self.dk)
        sigma = max(float(dist_sigma), 1e-6)
        scale = max(float(coexpr_scale), 1e-6)
        tau = max(float(temperature), 1e-6) if temperature is not None else 1.0

        def aggregate(nodes, ids, valid):
            batch, width = ids.shape
            sources = src[ids]
            ea = edge_attr6[ids]
            coexpr = ea[..., 1:2]
            if coexpr_log1p:
                coexpr = torch.log1p(coexpr.clamp_min(0))
            u = self.phi(
                torch.cat(
                    (
                        torch.exp(-ea[..., :1] / sigma),
                        coexpr / scale,
                        ea[..., 3:6].clamp(-10, 10),
                        self.lr_emb(ea[..., 2].long()),
                        endpoints[sources],
                        receiver_features[nodes, None].expand(-1, width, -1),
                    ),
                    dim=-1,
                )
            )
            if self.edge_attention is not None:
                u = self.edge_attention(u, valid)

            # Standardize only endpoint compatibility. Centering the full score
            # would erase shared receiver context and all singleton information.
            dot = (q[nodes, None] * k[sources]).sum(-1) / (math.sqrt(self.dk) * tau)
            keep = valid.unsqueeze(-1)
            count = keep.sum(1, keepdim=True).to(dot.dtype)
            mean = (dot * keep).sum(1, keepdim=True) / count
            centered = (dot - mean) * keep
            var = centered.square().sum(1, keepdim=True) / count
            logits = torch.tanh(centered / (torch.sqrt(var + 1e-6) + 1e-6) + F.linear(u, self.wb))
            weights = torch.softmax(logits.masked_fill(~keep, -torch.inf), dim=1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            messages = v[sources] + self.edge_value(u).view(batch, width, self.heads, self.dk)
            result = (weights.unsqueeze(-1) * messages).sum(1).reshape(batch, self.out_dim)
            return result, logits

        node_ids, messages, edge_ids, scores = [], [], [], []
        for nodes, ids, valid in batches:
            if self.training and torch.is_grad_enabled() and len(batches) > 1:
                out, logits = checkpoint(aggregate, nodes, ids, valid, use_reentrant=False)
            else:
                out, logits = aggregate(nodes, ids, valid)
            node_ids.append(nodes)
            messages.append(out)
            if return_logits:
                edge_ids.append(ids[valid])
                scores.append(logits[valid])
        out = x.new_zeros(n_nodes, self.out_dim)
        if messages:
            out = out.index_copy(0, torch.cat(node_ids), torch.cat(messages))
        result = F.dropout(self.proj(out), p=self.dropout, training=self.training)
        logits = None
        if return_logits:
            logits = x.new_empty(src.numel(), self.heads)
            if scores:
                logits = logits.index_copy(0, torch.cat(edge_ids), torch.cat(scores))
        return result, logits


class EdgeAwareEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        heads: int,
        lr_vocab: int,
        lr_embed_dim: int,
        edge_mlp_hidden: int,
        edge_bias_dim: int,
        dropout: float,
        *,
        context_dim: int = 16,
    ):
        super().__init__()
        if num_layers < 1 or context_dim < 0:
            raise ValueError("Expected at least one layer and a nonnegative context dimension")
        self.context_dim = context_dim
        self.endpoint_projection = nn.Linear(in_dim, 16)
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            [
                EdgeAwareAttnLayer(
                    in_dim=dims[i],
                    out_dim=dims[i + 1],
                    heads=heads,
                    lr_vocab=lr_vocab,
                    lr_embed_dim=lr_embed_dim,
                    edge_mlp_hidden=edge_mlp_hidden,
                    edge_bias_dim=edge_bias_dim,
                    dropout=dropout,
                    endpoint_dim=self.endpoint_projection.out_features,
                    context_dim=context_dim,
                    refine_edges=(i == num_layers - 1),
                )
                for i in range(num_layers)
            ]
        )

        # Learnable scaling for each CMI term (applied when concatenating onto edge features).
        # We do not fuse CMIs into one edge-feature score; all three channels
        # are retained independently with alpha, beta, and gamma scaling.
        # Normalization to (0,1) is done via sigmoid(z-score) for stability & differentiability.
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.cmi_norm_eps = 1e-6

    @staticmethod
    def _sigmoid_zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = x.float()
        mu = x.mean()
        sd = x.std(unbiased=False)
        return torch.sigmoid((x - mu) / (sd + eps))

    def compose_edge_attr6(
        self,
        edge_attr3: torch.Tensor,
        I1: torch.Tensor,
        I2: torch.Tensor,
        I3: torch.Tensor,
    ) -> torch.Tensor:
        """Return edge_attr6 = [distance_px, coexpr, lr_id, α·I1, β·I2, γ·I3].

        The 3 CMI channels are independently normalized to (0,1) by sigmoid(z-score),
        then scaled by learnable scalars (alpha/beta/gamma).
        """
        c1 = self._sigmoid_zscore(I1, self.cmi_norm_eps) * self.alpha
        c2 = self._sigmoid_zscore(I2, self.cmi_norm_eps) * self.beta
        c3 = self._sigmoid_zscore(I3, self.cmi_norm_eps) * self.gamma
        # keep base 3 dims as-is
        return torch.cat([edge_attr3, c1.unsqueeze(1), c2.unsqueeze(1), c3.unsqueeze(1)], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr6: torch.Tensor,
        dist_sigma: float,
        coexpr_log1p: bool,
        coexpr_scale: float,
        temperature: float,
        return_last_logits: bool = False,
        *,
        context: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Use the initial multimodal cell states and receiver contexts at every layer."""
        if self.context_dim:
            if context is None or len(context) != 2:
                raise ValueError("Expected context=(local, global) for the receiver cells")
            if any(t.shape != (x.size(0), self.context_dim) for t in context):
                raise ValueError(f"Both context tensors must have shape ({x.size(0)}, {self.context_dim})")
        elif context is not None:
            raise ValueError("context must be None when context_dim=0")
        endpoints = self.endpoint_projection(x)
        receiver = endpoints
        if context is not None:
            local, global_ = context
            receiver = torch.cat([endpoints, local.to(endpoints), global_.to(endpoints)], dim=-1)
        edge_budget = max(1, int(os.environ.get("CCC_ATTN_CHUNK", "100000")))
        batches = list(_receiver_batches(edge_index[1].long(), x.size(0), edge_budget))
        logits = None
        for i, layer in enumerate(self.layers):
            x, logits = layer(
                x,
                edge_index,
                edge_attr6,
                dist_sigma,
                coexpr_log1p,
                coexpr_scale,
                temperature,
                return_logits=(return_last_logits and i == len(self.layers) - 1),
                endpoints=endpoints,
                receiver_features=receiver,
                batches=batches,
            )
            x = F.elu(x)
        return x, logits


# Retained-edge prediction on a masked communication graph


class EdgeDecoder(nn.Module):
    """Predict retained edges from node embeddings, distance and LR identity."""

    def __init__(
        self,
        node_dim: int,
        lr_vocab: int,
        lr_embed_dim: int = 32,
        hidden: int = 128,
        dropout: float = 0.2,
        use_coexpr: bool = False,
        use_cmi: bool = False,
    ):
        super().__init__()
        self.use_coexpr = bool(use_coexpr)
        self.use_cmi = bool(use_cmi)

        self.lr_emb = nn.Embedding(lr_vocab, lr_embed_dim)

        feat_dim = 1 + lr_embed_dim
        if self.use_coexpr:
            feat_dim += 1
        if self.use_cmi:
            feat_dim += 3

        in_dim = node_dim * 4 + feat_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor, edge_attr6: torch.Tensor) -> torch.Tensor:
        src = edge_index[0].long()
        dst = edge_index[1].long()

        zs = z[src]
        zd = z[dst]

        feat = [zs, zd, zs * zd, torch.abs(zs - zd)]

        dist = edge_attr6[:, 0].float().unsqueeze(1)
        lr_id = edge_attr6[:, 2].long()
        lr_vec = self.lr_emb(lr_id)

        edge_feat = [dist, lr_vec]
        if self.use_coexpr:
            edge_feat.append(edge_attr6[:, 1].float().unsqueeze(1))
        if self.use_cmi:
            edge_feat.append(edge_attr6[:, 3:6].float())

        x = torch.cat(feat + edge_feat, dim=1)
        logit = self.mlp(x).view(-1)
        return logit


# Diagnostics helpers


def degree_stats(edge_index: np.ndarray, N: int) -> dict[str, Any]:
    src = edge_index[0]
    dst = edge_index[1]
    out_deg = np.bincount(src, minlength=N)
    in_deg = np.bincount(dst, minlength=N)

    def _summ(deg, name):
        return {
            "name": name,
            "min": int(deg.min()),
            "max": int(deg.max()),
            "mean": float(deg.mean()),
            "median": float(np.median(deg)),
            "p0": int(np.percentile(deg, 0)),
            "p25": int(np.percentile(deg, 25)),
            "p50": int(np.percentile(deg, 50)),
            "p75": int(np.percentile(deg, 75)),
            "p95": int(np.percentile(deg, 95)),
            "p99": int(np.percentile(deg, 99)),
            "zero_frac": float((deg == 0).mean()),
        }

    return {"out_degree": _summ(out_deg, "out_degree"), "in_degree": _summ(in_deg, "in_degree")}


def build_lr_meta_map(pairs_kept: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out = {}
    for d in pairs_kept:
        pid = int(d["pair_id"])
        out[pid] = {
            "ligand": d.get("ligand", ""),
            "receptor": d.get("receptor", ""),
            "pathway": d.get("pathway", ""),
            "mechanism": d.get("mechanism", ""),
        }
    return out


def global_topk_mask(
    strength: np.ndarray,
    keep_top_percent: float,
    min_keep: int,
    max_keep: int,
    use_min_keep: bool,
) -> np.ndarray:
    """Global top-percent edge filter (CellNEST-style).

    Keep the top `keep_top_percent`% edges by `strength` over *all* edges.
    """
    strength = np.asarray(strength)
    E = int(strength.shape[0])
    keep = np.zeros((E,), dtype=bool)
    if E == 0:
        return keep

    k = int(math.ceil(E * (float(keep_top_percent) / 100.0)))

    if use_min_keep:
        k = max(int(min_keep), k)
    else:
        k = max(1, k)

    k = min(int(max_keep), k, E)

    topk = np.argpartition(-strength, kth=k - 1)[:k]
    keep[topk] = True
    return keep


def aggregate_strength(strength_runs: np.ndarray, method: str) -> np.ndarray:
    method = str(method).lower()
    if method == "mean":
        return strength_runs.mean(axis=0)
    if method == "median":
        return np.median(strength_runs, axis=0)
    if method == "rank_mean":
        R, E = strength_runs.shape
        ranks = np.zeros((R, E), dtype=np.float32)
        for r in range(R):
            order = np.argsort(-strength_runs[r])
            rr = np.empty(E, dtype=np.int64)
            rr[order] = np.arange(E)
            ranks[r] = rr
        mean_rank = ranks.mean(axis=0)
        return 1.0 / (1.0 + mean_rank)
    raise ValueError(f"Unknown ensemble.agg: {method}")


def minmax_01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    mn = float(x.min())
    mx = float(x.max())
    if (mx - mn) <= eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn + eps)


def _crop_square_mask_np(mask: np.ndarray, cx: float, cy: float, ps: int) -> np.ndarray:
    """Return the instance labels, with zero background beyond the image."""
    height, width = mask.shape
    x, y = int(round(cx)) - ps // 2, int(round(cy)) - ps // 2
    if 0 <= x and x + ps <= width and 0 <= y and y + ps <= height:
        return mask[y : y + ps, x : x + ps]
    x0, x1 = max(0, x), min(width, x + ps)
    y0, y1 = max(0, y), min(height, y + ps)
    crop = np.zeros((ps, ps), dtype=mask.dtype)
    if x1 > x0 and y1 > y0:
        crop[y0 - y : y1 - y, x0 - x : x1 - x] = mask[y0:y1, x0:x1]
    return crop


def build_cell_he_patches(
    he: np.ndarray,
    mask: np.ndarray | None,
    coords_xy: np.ndarray,
    cell_ids: np.ndarray | None,
    patch_size_px: int,
    mode: str = "square",
) -> np.ndarray:
    """
    Build per-cell HE patches as uint8 [N, ps, ps, 3].

    mode:
      - "square" keeps the full square centred on the cell.
      - "masked_cell" keeps only the segmented cell area inside the crop.
    """
    ps = int(patch_size_px)
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    N = int(coords_xy.shape[0])
    patches = np.zeros((N, ps, ps, 3), dtype=np.uint8)

    mode = str(mode).lower().strip()
    if mode not in {"square", "masked_cell"}:
        raise ValueError(f"Unknown build_cell_he_patches mode: {mode}")

    mask_np = None
    is_binary_like = True
    if mode == "masked_cell":
        if mask is None:
            raise ValueError("mode='masked_cell' requires a segmentation mask")
        mask_np = mask
        if mask_np.dtype not in (np.int32, np.int64, np.uint16, np.uint8):
            mask_np = mask_np.astype(np.int32)
        uniq = np.unique(mask_np)
        is_binary_like = (uniq.size <= 3) and (set(map(int, uniq.tolist())) <= {0, 1, 255})

    for i in range(N):
        cx, cy = float(coords_xy[i, 0]), float(coords_xy[i, 1])
        rgb = _crop_square_rgb(he, cx, cy, ps)
        if he.dtype.kind == "f":
            rgb = (rgb * 255.0).astype(np.uint8)
        if mode == "square":
            patches[i] = rgb
        else:
            msk = _crop_square_mask_np(mask_np, cx, cy, ps)
            if is_binary_like:
                keep = msk > 0
            else:
                lbl = None
                if cell_ids is not None:
                    cid = int(cell_ids[i])
                    if (msk == cid).any():
                        lbl = cid
                if lbl is None:
                    cand = i + 1
                    if (msk == cand).any():
                        lbl = cand
                if lbl is None:
                    keep = msk > 0
                else:
                    keep = msk == lbl

            out = rgb.copy()
            out[~keep] = 0
            patches[i] = out

    return patches


def build_volume3d_he_patches(
    *,
    he_by_slice_offset: dict[int, np.ndarray],
    mask_by_slice_offset: dict[int, np.ndarray] | None,
    coords_xy: np.ndarray,
    node_slice_offset: np.ndarray,
    cell_ids: np.ndarray | None,
    patch_size_px: int,
    mode: str = "square",
) -> np.ndarray:
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    node_slice_offset = np.asarray(node_slice_offset, dtype=np.int64).reshape(-1)
    N = int(coords_xy.shape[0])
    ps = int(patch_size_px)
    patches = np.zeros((N, ps, ps, 3), dtype=np.uint8)
    for off in sorted(set(node_slice_offset.tolist())):
        idx = np.nonzero(node_slice_offset == int(off))[0]
        if idx.size == 0:
            continue
        he_np = he_by_slice_offset[int(off)]
        mask_np = None if mask_by_slice_offset is None else mask_by_slice_offset.get(int(off), None)
        cell_ids_sub = None if cell_ids is None else np.asarray(cell_ids)[idx]
        patches[idx] = build_cell_he_patches(
            he=he_np,
            mask=mask_np,
            coords_xy=coords_xy[idx],
            cell_ids=cell_ids_sub,
            patch_size_px=patch_size_px,
            mode=mode,
        )
    return patches


class STGeneMLP(nn.Module):
    """MLP to embed per-cell gene expression vector -> low-dim node ST embedding."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        in_dim = int(in_dim)
        hidden = int(hidden)
        out_dim = int(out_dim)
        num_layers = int(max(1, num_layers))

        layers: list[nn.Module] = []
        d0 = in_dim
        if num_layers == 1:
            layers.append(nn.Linear(d0, out_dim))
        else:
            layers.append(nn.Linear(d0, hidden))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden, hidden))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NodeFeatureEncoder(nn.Module):
    """
    Produce node features by:
      HE patch -> pretrained encoder embedding (optional finetune)
      ST expr  -> MLP embedding (trainable)
      fusion   -> concat
      optional -> concat coords (controlled by cfg['model']['add_coords'])
    """

    def __init__(
        self,
        *,
        gene_dim: int,
        st_hidden: int,
        st_out_dim: int,
        st_num_layers: int,
        st_dropout: float,
        he_hf_model_id: str,
        he_timm_prefix: str,
        he_input_size: int,
        he_out_dim: int,
        he_patch_size_px: int,
        he_batch_size: int,
        he_finetune: bool,
        he_normalize_imagenet: bool,
        precompute_he_if_frozen: bool,
        device: torch.device,
    ):
        super().__init__()
        self.device = device

        self.he_patch_size_px = int(he_patch_size_px)
        self.he_batch_size = int(he_batch_size)
        self.he_out_dim = int(he_out_dim)
        self.he_finetune = bool(he_finetune)
        self.precompute_he_if_frozen = bool(precompute_he_if_frozen)

        self.st_mlp = STGeneMLP(
            in_dim=gene_dim,
            hidden=st_hidden,
            out_dim=st_out_dim,
            num_layers=st_num_layers,
            dropout=st_dropout,
        )

        enc = load_prov_gigapath_tile_encoder(
            hf_model_id=he_hf_model_id,
            timm_prefix=he_timm_prefix,
            device=str(device),
        )
        self.he_encoder = HEEncoderWrapper(
            encoder=enc,
            input_size=int(he_input_size),
            finetune=bool(he_finetune),
            normalize_imagenet=bool(he_normalize_imagenet),
        )

    @torch.no_grad()
    def precompute_he_embedding(self, he_patches_u8: torch.Tensor) -> torch.Tensor:
        """Precompute HE embedding on current device, return CPU tensor [N, D] float16. Only valid when he_finetune=False."""
        if self.he_finetune:
            raise RuntimeError("precompute_he_embedding requires he_finetune=False")
        self.he_encoder.eval()

        N = int(he_patches_u8.size(0))
        outs: list[torch.Tensor] = []
        bs = max(1, int(self.he_batch_size))
        for i in range(0, N, bs):
            xb = he_patches_u8[i : i + bs].to(self.device, non_blocking=True)
            emb = self.he_encoder(xb, amp=True)
            outs.append(emb.detach().to("cpu", dtype=torch.float16))
        return torch.cat(outs, dim=0)

    def _embed_he(self, he_patches_u8: torch.Tensor) -> torch.Tensor:
        """Checkpoint trainable batches so activations do not accumulate across cells."""
        train_he = self.training and self.he_finetune and torch.is_grad_enabled()
        bs = max(1, self.he_batch_size)
        if train_he:
            bs = min(bs, 4)
        batches = []
        for patches in he_patches_u8.split(bs):
            images = patches.to(self.device, non_blocking=True)
            if train_he:
                embedding = checkpoint(self.he_encoder, images, use_reentrant=False)
            else:
                embedding = self.he_encoder(images)
            batches.append(embedding)
        return torch.cat(batches).float()

    def _embed_st(self, expr_log_cpu: torch.Tensor, st_batch_size: int = 256) -> torch.Tensor:
        """Embed ST gene vectors in batches to avoid moving full [N,G] to GPU."""
        N = int(expr_log_cpu.size(0))
        outs: list[torch.Tensor] = []
        bs = max(1, int(st_batch_size))
        for i in range(0, N, bs):
            xb = expr_log_cpu[i : i + bs].to(self.device, non_blocking=True)
            outs.append(self.st_mlp(xb))
        return torch.cat(outs, dim=0)

    def forward(
        self,
        *,
        expr_log_cpu: torch.Tensor,
        coords_cpu: torch.Tensor,
        add_coords: bool,
        he_patches_u8: torch.Tensor | None = None,
        he_emb_cpu: torch.Tensor | None = None,
        morph_feat_cpu: torch.Tensor | None = None,
        st_batch_size: int = 256,
    ) -> torch.Tensor:
        st_emb = self._embed_st(expr_log_cpu, st_batch_size=st_batch_size)

        if he_emb_cpu is not None:
            he_emb = he_emb_cpu.to(self.device, non_blocking=True).float()
        else:
            if he_patches_u8 is None:
                raise ValueError("Need he_patches_u8 when he_emb_cpu is None")
            he_emb = self._embed_he(he_patches_u8)
            if he_emb.ndim == 3:
                he_emb = he_emb.mean(dim=1)

        if morph_feat_cpu is not None:
            mf = morph_feat_cpu.to(self.device, non_blocking=True).float()
            he_emb = torch.cat([he_emb, mf], dim=1)

        x = torch.cat([he_emb, st_emb], dim=1)

        if add_coords:
            x = torch.cat([x, coords_cpu.to(self.device, non_blocking=True).float()], dim=1)
        return x
