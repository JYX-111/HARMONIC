"""Image encoding and receiver-centred anatomical contexts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def load_prov_gigapath_tile_encoder(
    hf_model_id: str = "prov-gigapath/prov-gigapath",
    timm_prefix: str = "hf-hub:",
    device: str = "cuda",
) -> nn.Module:
    """Use the standard Hugging Face credentials and weight cache via timm."""
    import timm

    model = timm.create_model(timm_prefix + hf_model_id, pretrained=True, num_classes=0)
    return model.to(device).eval()


class HEEncoderWrapper(nn.Module):
    """Encode RGB patches. In fine-tuning mode both backbone and residual head learn."""

    def __init__(
        self,
        encoder: nn.Module,
        input_size: int = 224,
        finetune: bool = False,
        normalize_imagenet: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.input_size = int(input_size)
        self.normalize = normalize_imagenet
        self.finetune = finetune
        dim = getattr(encoder, "num_features", None) or getattr(encoder, "embed_dim", None)
        if not isinstance(dim, int) or dim < 1:
            raise ValueError("The tile encoder must declare its embedding dimension.")
        hidden = max(32, dim // 2)
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        # Start at the pretrained embedding without suppressing the gradient.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head_scale = nn.Parameter(torch.tensor(1.0 if finetune else 0.0))
        self.requires_grad_(finetune)
        self.train(finetune)

    def train(self, mode: bool = True):
        return super().train(mode and self.finetune)

    @staticmethod
    def _to_bchw(x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expect 4D tensor, got {tuple(x.shape)}")
        if x.shape[1] == 3:
            return x
        if x.shape[-1] == 3:
            return x.permute(0, 3, 1, 2).contiguous()
        raise ValueError(f"Unrecognized image tensor shape={tuple(x.shape)}")

    def forward(self, images: torch.Tensor, amp: bool = True) -> torch.Tensor:
        x = self._to_bchw(images)
        x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()

        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
            )

        if self.normalize:
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x = (x - mean) / (std + 1e-6)

        # Preserve the outer no_grad context for CMI computation and inference.
        if amp and x.is_cuda and (not self.finetune or torch.cuda.is_bf16_supported()):
            dtype = torch.bfloat16 if self.finetune else torch.float16
            with torch.autocast(device_type="cuda", dtype=dtype):
                out = self.encoder(x)
        else:
            out = self.encoder(x)
        if isinstance(out, dict):
            for k in ["emb", "embedding", "feat", "features", "pooled", "last_hidden_state"]:
                if k in out:
                    out = out[k]
                    break
        if not torch.is_tensor(out):
            raise TypeError(f"Encoder output must be Tensor or dict-of-Tensor, got {type(out)}")

        if out.ndim == 3:
            out = out.mean(dim=1)
        if out.ndim != 2:
            raise ValueError(f"Encoder output must be [B,D], got {tuple(out.shape)}")
        if self.finetune:
            base = out.float()
            return base + self.head_scale * self.head(base)
        return out


def validate_rgb(array: np.ndarray, source: str | Path) -> np.ndarray:
    """Check the image scale once at load time, keeping memory-mapped arrays intact."""
    if array.ndim != 3 or array.shape[2] != 3 or not array.size:
        raise ValueError(f"Expected an RGB image [H, W, 3] in {source}, got {array.shape}.")
    if array.dtype != np.uint8 and not (array.dtype.kind == "f" and array.min() >= 0 and array.max() <= 1):
        raise ValueError(f"Expected uint8 or finite floating-point RGB values in [0, 1] in {source}.")
    return array


def _crop_square_rgb(he: np.ndarray, cx: float, cy: float, ps: int) -> np.ndarray:
    """Reflect only the requested pixels at a boundary, without padding the slide."""
    height, width = he.shape[:2]
    x, y = int(round(cx)) - ps // 2, int(round(cy)) - ps // 2
    if 0 <= x and x + ps <= width and 0 <= y and y + ps <= height:
        return he[y : y + ps, x : x + ps]
    xs = _reflected_axis(cx, ps, width)
    ys = _reflected_axis(cy, ps, height)
    return he[np.ix_(ys, xs)]


def _crop_square_rgb_from_map(
    he_by_slice: dict[int, np.ndarray],
    slice_offset: int,
    cx: float,
    cy: float,
    ps: int,
) -> np.ndarray:
    if int(slice_offset) not in he_by_slice:
        raise KeyError(f"Missing HE for slice_offset={slice_offset}")
    return _crop_square_rgb(he_by_slice[int(slice_offset)], cx, cy, ps)


def _parse_xy_from_sample_id(sample_id: str) -> tuple[int, int]:
    """Parse folder name 'x_y' -> (x, y)."""
    parts = str(sample_id).split("_")
    if len(parts) != 2:
        raise ValueError(f"Expect sample_id as 'x_y', got: {sample_id}")
    return int(parts[0]), int(parts[1])


def load_global_he_image(path: str | Path) -> np.ndarray:
    """Load a pre-built global HE mosaic from .npy or .npz (expects RGB [H,W,3])."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"global_he_path not found: {p}")
    if p.suffix.lower() == ".npy":
        arr = np.load(p, mmap_mode="r")
    elif p.suffix.lower() == ".npz":
        with np.load(p) as npz:
            names = ("he", "img", "image", "mosaic", "he_global")
            key = next((k for k in names if k in npz.files), npz.files[0])
            arr = npz[key]
    else:
        raise ValueError(f"Unsupported global_he_path suffix: {p.suffix} (only .npy/.npz)")
    return validate_rgb(arr, p)


def stitch_global_he_grid(
    sample_dir: Path,
    radius_tiles: int,
    he_filename: str = "HE.npy",
    center_fallback: str = "repeat",  # repeat | zeros
    repeated_origins: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """
    Build a global HE mosaic by stitching a (2r+1)×(2r+1) neighborhood centered at sample_dir (x_y).

    - Tiles are assumed to be saved per-sample as: <sample_dir>/<he_filename>, e.g. HE.npy
    - sample_dir name must be "x_y" (x=col, y=row), y increases downward.

    If a neighbor tile is missing:
      - 'repeat': use center tile
      - 'zeros' : fill zeros

    Returns
    -------
    he_mosaic : np.ndarray [H*(2r+1), W*(2r+1), 3]
    """
    r = int(radius_tiles)
    if r < 0:
        raise ValueError(f"radius_tiles must be >=0, got {r}")

    sample_dir = Path(sample_dir)
    center_path = sample_dir / he_filename
    if not center_path.exists():
        raise FileNotFoundError(f"Center HE file not found: {center_path}")
    he_center = load_global_he_image(center_path)

    tile_h, tile_w = int(he_center.shape[0]), int(he_center.shape[1])
    cx, cy = _parse_xy_from_sample_id(sample_dir.name)

    grid = 2 * r + 1
    mosaic = np.zeros((tile_h * grid, tile_w * grid, 3), dtype=he_center.dtype)

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            nx, ny = cx + dx, cy + dy
            n_dir = sample_dir.parent / f"{nx}_{ny}"
            n_path = n_dir / he_filename

            if dx == dy == 0:
                he_tile = he_center
            elif n_path.exists():
                he_tile = load_global_he_image(n_path)
                if he_tile.shape != he_center.shape:
                    raise ValueError(
                        f"Neighbor tile shape mismatch: {n_path} has {he_tile.shape}, "
                        f"expected {he_center.shape}"
                    )
                if he_tile.dtype.kind != he_center.dtype.kind:
                    raise ValueError(f"Use the same RGB scale for {n_path} and {center_path}.")
            else:
                if center_fallback == "repeat":
                    he_tile = he_center
                    if repeated_origins is not None:
                        repeated_origins.append(((dx + r) * tile_w, (dy + r) * tile_h))
                elif center_fallback == "zeros":
                    he_tile = np.zeros_like(he_center)
                else:
                    raise ValueError(f"Unknown center_fallback={center_fallback}")

            oy = (dy + r) * tile_h
            ox = (dx + r) * tile_w
            mosaic[oy : oy + tile_h, ox : ox + tile_w, :] = he_tile

    return mosaic


def _reflected_axis(center: float, size: int, length: int) -> np.ndarray:
    """Map an RGB crop back to source pixels, including np.pad(mode='reflect')."""
    if length == 1:
        return np.zeros(size, dtype=np.intp)
    period = 2 * (length - 1)
    pos = (int(round(center)) - size // 2 + np.arange(size)) % period
    return np.minimum(pos, period - pos)


class LocalReceiverMask:
    """Remove only the receiver's instance from its local RGB input, before resize."""

    def __init__(self, cell_ids, offsets, masks, tiles, mosaics, repeated_origins=()):
        if cell_ids is None or len(cell_ids) != len(offsets):
            raise ValueError("Local masking needs one instance ID per cell in cell_ids")
        self.labels = []
        self.sources = {}
        self.counts = np.zeros(len(cell_ids), dtype=np.int64)
        seen = set()
        for cid, off in zip(cell_ids, offsets):
            off = int(off)
            try:
                label = int(cid)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Expected a numeric instance ID, got {cid!r}") from exc
            if label <= 0 or (isinstance(cid, (float, np.floating)) and cid != label):
                raise ValueError(f"Expected a positive integer instance ID, got {cid!r}")
            if (off, label) in seen:
                raise ValueError(f"Duplicate cell ID {label} within slice {off}")
            seen.add((off, label))
            self.labels.append(label)
            if off in self.sources:
                continue
            if masks.get(off) is None:
                raise ValueError(f"Local masking requires an instance mask for slice {off}")
            mask = np.asarray(masks[off])
            h, w = tiles[off].shape[:2]
            if mask.shape != (h, w):
                raise ValueError(f"Slice {off}: mask {mask.shape} and H&E {(h, w)} must align")
            if mask.dtype.kind == "f" and np.isfinite(mask).all() and (mask == np.floor(mask)).all():
                mask = mask.astype(np.int64)
            if mask.dtype.kind not in "iu" or mask.min() < 0:
                raise ValueError("An instance mask must contain nonnegative integer labels")
            height, width = mosaics[off].shape[:2]
            origin = ((width - w) // 2, (height - h) // 2)
            self.sources[off] = (mask, height, width, [origin, *repeated_origins])

    def __call__(self, rgb, i, off, cx, cy):
        mask, height, width, origins = self.sources[off]
        label = self.labels[i]
        xs = _reflected_axis(cx, rgb.shape[1], width)
        ys = _reflected_axis(cy, rgb.shape[0], height)
        target = np.zeros(rgb.shape[:2], dtype=bool)
        for k, (ox, oy) in enumerate(origins):
            # A real neighbouring tile can reuse the ID. Only the centre tile
            # and its synthetic copies (missing-tile fallback) own this mask.
            x = np.flatnonzero((xs >= ox) & (xs < ox + mask.shape[1]))
            y = np.flatnonzero((ys >= oy) & (ys < oy + mask.shape[0]))
            if k and (not x.size or not y.size):
                continue
            labels = mask[np.ix_(ys[y] - oy, xs[x] - ox)]
            hit = labels == label
            if k == 0:
                if not hit.any():
                    raise ValueError(
                        f"Cell {label} in slice {off} has no instance pixels in its "
                        "local window. Check mask labels and H&E registration."
                    )
                # Estimate the background from a tight box with a 3 px margin.
                # Exclude every labelled cell from the colour estimate.
                rows = np.flatnonzero(hit.any(axis=1))
                cols = np.flatnonzero(hit.any(axis=0))
                sy = slice(max(0, rows[0] - 3), rows[-1] + 4)
                sx = slice(max(0, cols[0] - 3), cols[-1] + 4)
                background = rgb[np.ix_(y[sy], x[sx])][labels[sy, sx] == 0]
                if not len(background):
                    background = rgb[np.ix_(y, x)][labels == 0]
                if len(background):
                    fill = np.median(background, axis=0)
                else:
                    fill = 255 if rgb.dtype.kind in "iu" else 1.0
            target[np.ix_(y, x)] = hit
        self.counts[i] = np.count_nonzero(target)
        result = rgb.copy()  # crops can be views of the shared H&E mosaic
        result[target] = fill
        return result


@torch.no_grad()
def compute_z_only_allcells(
    he: np.ndarray,
    coords_xy: np.ndarray,
    encoder: HEEncoderWrapper,
    device: torch.device,
    patch_size_px: int,
    batch_size: int = 64,
    max_pre_resize_batch_mb: float = 256.0,
    out_device: str = "cpu",
    out_dtype: torch.dtype = torch.float16,
    amp: bool = True,
    receiver_mask: LocalReceiverMask | None = None,
) -> torch.Tensor:
    """Encode patches in cell order using the single-tile mask coordinates."""
    return compute_z_only_allcells_multi(
        {0: he},
        coords_xy,
        np.zeros(len(coords_xy), dtype=np.int64),
        encoder,
        device,
        patch_size_px,
        batch_size,
        max_pre_resize_batch_mb,
        out_device,
        out_dtype,
        amp,
        receiver_mask,
    )


@torch.no_grad()
def compute_z_only_allcells_multi(
    he_by_slice: dict[int, np.ndarray],
    coords_xy: np.ndarray,
    node_slice_offset: np.ndarray,
    encoder: HEEncoderWrapper,
    device: torch.device,
    patch_size_px: int,
    batch_size: int = 64,
    max_pre_resize_batch_mb: float = 256.0,
    out_device: str = "cpu",
    out_dtype: torch.dtype = torch.float16,
    amp: bool = True,
    receiver_mask: LocalReceiverMask | None = None,
) -> torch.Tensor:
    """
    Compute per-cell patch embeddings when nodes come from multiple slices.
    """
    ps = int(patch_size_px)
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    node_slice_offset = np.asarray(node_slice_offset, dtype=np.int64).reshape(-1)
    N = int(coords_xy.shape[0])
    if node_slice_offset.shape[0] != N:
        raise ValueError(f"node_slice_offset length mismatch: expect {N}, got {node_slice_offset.shape[0]}")
    if len({image.dtype.kind for image in he_by_slice.values()}) > 1:
        raise ValueError("Use the same RGB scale across all slices.")

    # Limit memory before large physical windows are resized by the encoder.
    max_bytes = max(1.0, float(max_pre_resize_batch_mb)) * 1024**2
    step = max(1, min(int(batch_size), int(max_bytes // (ps * ps * 3 * 4))))
    chunks = []
    start = 0
    while start < N:
        end = min(start + step, N)
        patches = []
        for i in range(start, end):
            x, y = map(float, coords_xy[i])
            offset = int(node_slice_offset[i])
            patch = _crop_square_rgb_from_map(he_by_slice, offset, x, y, ps)
            if receiver_mask is not None:
                patch = receiver_mask(patch, i, offset, x, y)
            patches.append(patch)
        batch = embedding = None
        try:
            batch = torch.from_numpy(np.stack(patches)).to(device=device)
            embedding = encoder(batch, amp=amp)
            chunks.append(embedding.to(device=out_device, dtype=out_dtype))
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or step == 1:
                raise
            step //= 2
            continue
        finally:
            del batch, embedding
        start = end
    return torch.cat(chunks, dim=0)


def orthogonalize_local_by_global(
    local_feat: torch.Tensor,
    global_feat: torch.Tensor,
    ridge_lambda: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Orthogonalize local confounder by removing the part explained by global:

        L_tilde = L - E[L | G]

    We fit a (ridge) linear model across cells in the sample:
        L ≈ G W + b

    local_feat/global_feat are expected on CPU (proj_device), float32/float16.
    Returns L_tilde on the same device as inputs.
    """
    if local_feat.shape[0] != global_feat.shape[0]:
        raise ValueError(f"N mismatch: local={local_feat.shape}, global={global_feat.shape}")
    dev = local_feat.device
    L = local_feat.detach().float().cpu().numpy().astype(np.float64)  # [N,dl]
    G = global_feat.detach().float().cpu().numpy().astype(np.float64)  # [N,dg]
    N, dg = G.shape
    dl = L.shape[1]

    # add intercept
    G1 = np.concatenate([G, np.ones((N, 1), dtype=np.float64)], axis=1)  # [N, dg+1]
    lam = float(ridge_lambda)
    A = (G1.T @ G1) + lam * np.eye(dg + 1, dtype=np.float64)
    B = G1.T @ L
    W = np.linalg.solve(A, B)  # [dg+1, dl]
    L_pred = G1 @ W
    L_res = (L - L_pred).astype(np.float32)

    out = torch.from_numpy(L_res).to(device=dev)
    stats = {
        "ridge_lambda": float(lam),
        "dg": float(dg),
        "dl": float(dl),
    }
    return out, stats
