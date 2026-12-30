"""Multimodal niche construction and spatial label smoothing."""

from __future__ import annotations

import math

import numpy as np
from sklearn.utils.extmath import randomized_svd


def _expression_pcs(expr: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    """Truncated PCA on gene-centered profiles, leaving the CMI input untouched."""
    n, genes = expr.shape
    k = min(n - 1, genes, int(n_components))
    if k <= 0:
        return np.empty((n, 0), dtype=np.float32)
    centered = np.subtract(expr, expr.mean(axis=0, dtype=np.float64), dtype=np.float32)
    if not centered.any():
        return np.empty((n, 0), dtype=np.float32)
    u, s, _ = randomized_svd(centered, n_components=k, n_iter=4, random_state=int(seed))
    # Discard numerical null directions before scaling each retained PC.
    keep = s > s[0] * 1e-6
    return u[:, keep] * s[keep]


def _balanced_block(values: np.ndarray, weight: float) -> np.ndarray:
    """Give a nonconstant modality total variance weight**2 regardless of its width."""
    sd = values.std(axis=0, dtype=np.float64)
    active = sd > 1e-6
    count = int(active.sum())
    if weight == 0 or not count:
        return np.empty((values.shape[0], 0), dtype=np.float32)
    x = values[:, active].astype(np.float64)
    x -= x.mean(axis=0)
    x *= weight / (math.sqrt(count) * sd[active])
    return x.astype(np.float32)


def _kmeans_pp_init(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ init. X: [N,D] -> centers: [K,D]."""
    N, D = X.shape
    centers = np.empty((K, D), dtype=np.float32)
    # first center
    idx0 = int(rng.integers(0, N))
    centers[0] = X[idx0]
    # distances to nearest center
    d2 = np.sum((X - centers[0]) ** 2, axis=1).astype(np.float64)
    for k in range(1, K):
        s = float(d2.sum())
        if not np.isfinite(s) or s <= 1e-12:
            # all points identical -> random
            centers[k] = X[int(rng.integers(0, N))]
            continue
        probs = d2 / s
        idx = int(rng.choice(N, p=probs))
        centers[k] = X[idx]
        d2 = np.minimum(d2, np.sum((X - centers[k]) ** 2, axis=1))
    return centers


def _kmeans_assign_labels(X: np.ndarray, C: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Assign each row of X to nearest center in C (squared Euclidean)."""
    N = X.shape[0]
    labels = np.empty((N,), dtype=np.int64)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        Xc = X[s:e]  # [b,D]
        # [b,K]
        d2 = ((Xc[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels[s:e] = d2.argmin(axis=1).astype(np.int64)
    return labels


def _kmeans_lloyd(
    X: np.ndarray,
    K: int,
    iters: int = 20,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple k-means (Lloyd). Returns (labels[N], centers[K,D])."""
    X = np.asarray(X, dtype=np.float32)
    N, D = X.shape
    rng = np.random.default_rng(int(seed))
    C = _kmeans_pp_init(X, K, rng)

    labels = _kmeans_assign_labels(X, C)
    for _ in range(int(iters)):
        prev = labels
        # update centers
        C_new = np.zeros((K, D), dtype=np.float32)
        counts = np.bincount(labels, minlength=K).astype(np.int64)
        np.add.at(C_new, labels, X)
        nonempty = counts > 0
        C_new[nonempty] /= counts[nonempty][:, None].astype(np.float32)

        # reinit empty clusters to far points (helps stability)
        if not np.all(nonempty):
            # distance to nearest center among non-empty
            C_ref = C_new[nonempty]
            d2 = ((X[:, None, :] - C_ref[None, :, :]) ** 2).sum(axis=2).min(axis=1)
            far_order = np.argsort(-d2)
            empties = np.nonzero(~nonempty)[0]
            for t, k in enumerate(empties.tolist()):
                C_new[k] = X[int(far_order[t % N])]

        C = C_new
        labels = _kmeans_assign_labels(X, C)

        if np.array_equal(labels, prev):
            break

    return labels.astype(np.int64), C.astype(np.float32)


def _davies_bouldin_index(X: np.ndarray, labels: np.ndarray, C: np.ndarray, eps: float = 1e-6) -> float:
    """Davies–Bouldin index (lower is better)."""
    X = np.asarray(X, dtype=np.float32)
    labels = labels.astype(np.int64)
    K = C.shape[0]

    # scatter per cluster: mean distance to centroid
    scat = np.zeros((K,), dtype=np.float32)
    counts = np.bincount(labels, minlength=K).astype(np.int64)
    for k in range(K):
        if counts[k] <= 0:
            scat[k] = 0.0
            continue
        pts = X[labels == k]
        scat[k] = float(np.sqrt(((pts - C[k]) ** 2).sum(axis=1)).mean())

    # centroid distances
    # [K,K]
    D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2) + eps).astype(np.float32)
    np.fill_diagonal(D, np.inf)

    # R_kl
    R = (scat[:, None] + scat[None, :]) / D
    db = float(np.max(R, axis=1).mean())
    if not np.isfinite(db):
        db = float("inf")
    return db


def _build_spatial_adj(
    coords_xy: np.ndarray,
    knn_k: int,
    max_edge_dist_px: float,
    knn_workers: int = 1,
) -> list[list[int]]:
    """Build undirected adjacency from kNN + distance threshold.

    For the aggregated 3D setting here, N is typically in the low-thousands.
    We therefore prefer a chunked brute-force implementation, which has proven
    much more stable than `cKDTree.query(...)` on duplicated slice coordinates.
    """
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    N = coords_xy.shape[0]
    adj: list[list[int]] = [[] for _ in range(N)]
    if N <= 1:
        return adj

    k = max(1, min(int(knn_k), N - 1))
    thr = float(max_edge_dist_px)
    thr2 = thr * thr
    chunk = 256 if N <= 4096 else 128

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        q = coords_xy[s:e]  # [b,2] or [b,3] including slice depth in pixels
        diff = q[:, None, :] - coords_xy[None, :, :]
        d2 = np.sum(diff * diff, axis=2, dtype=np.float32)  # [b,N]

        row_idx = np.arange(e - s)
        d2[row_idx, s + row_idx] = np.inf

        nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        nn_d2 = np.take_along_axis(d2, nn_idx, axis=1)

        for bi in range(e - s):
            ok = nn_d2[bi] <= thr2
            for j in nn_idx[bi][ok].tolist():
                adj[s + bi].append(j)
                adj[j].append(s + bi)
    # Mutual kNN pairs must cast only one vote per neighbor in either direction.
    return [sorted(set(neighbors)) for neighbors in adj]


def _split_by_connectivity(labels: np.ndarray, adj: list[list[int]]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Ensure each cluster is spatially connected; split disconnected components."""
    labels = labels.astype(np.int64)
    N = labels.shape[0]
    new_id = -np.ones((N,), dtype=np.int64)
    members: list[np.ndarray] = []
    cid = 0

    # group nodes by original label
    for k in np.unique(labels).tolist():
        nodes = np.nonzero(labels == k)[0].astype(np.int64)
        if nodes.size == 0:
            continue
        node_set = set(nodes.tolist())
        visited = set()
        for seed in nodes.tolist():
            if seed in visited:
                continue
            # BFS component
            q = [seed]
            comp = []
            while q:
                v = q.pop()
                if v in visited:
                    continue
                visited.add(v)
                comp.append(v)
                for u in adj[v]:
                    if u in node_set and u not in visited:
                        q.append(u)
            comp = np.array(sorted(comp), dtype=np.int64)
            new_id[comp] = cid
            members.append(comp)
            cid += 1

    if (new_id < 0).any():
        # should not happen, but keep safe
        un = np.nonzero(new_id < 0)[0].astype(np.int64)
        for v in un.tolist():
            new_id[v] = cid
            members.append(np.array([v], dtype=np.int64))
            cid += 1

    return new_id, members


def _spatial_majority_smooth(
    labels: np.ndarray,
    adj: list[list[int]],
    iters: int = 2,
) -> np.ndarray:
    """Simple spatial smoothing: each node takes majority label of its neighbors (+self) for a few iterations.

    This is a lightweight way to reduce 'salt-and-pepper' scattered clusters when K is small (e.g. 4-5).
    """
    labels = np.asarray(labels, dtype=np.int64).copy()
    N = labels.shape[0]
    if N == 0:
        return labels
    iters = max(0, int(iters))
    for _ in range(iters):
        new = labels.copy()
        for i in range(N):
            neigh = adj[i]
            if not neigh:
                continue
            vals = [labels[i]] + [labels[j] for j in neigh]
            # majority vote
            uniq, cnt = np.unique(np.array(vals, dtype=np.int64), return_counts=True)
            new[i] = int(uniq[int(cnt.argmax())])
        labels = new
    return labels


def build_small_spatial_clusters(
    coords_xy: np.ndarray,
    coords_z: np.ndarray | None = None,
    *,
    expr_features: np.ndarray,
    morph_features: np.ndarray,
    expr_pca_dim: int = 16,
    modality_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_size: int = 15,
    max_size: int = 25,  # kept for backward-compat; no longer used as a hard cap
    knn_k: int = 20,
    max_edge_dist_px: float = 120.0,
    candidate_cells_per_cluster: list[int] | None = None,
    kmeans_iters: int = 15,
    seed: int = 7,
    k_range: tuple[int, int] | None = (4, 8),
    fixed_k: int | None = None,
    smooth_iters: int = 2,
    enforce_connectivity: bool = False,
    knn_workers: int = 1,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Cluster cells using spatial coordinates, expression PCs and mask descriptors.

    The three modality weights scale standardized blocks in that order. Spatial
    voting uses the original coordinates and optional slice depth in pixel units.
    """
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    if coords_xy.ndim != 2 or coords_xy.shape[1] != 2:
        raise ValueError("coords_xy must have shape [N, 2]")
    N = int(coords_xy.shape[0])
    spatial = coords_xy
    if coords_z is not None:
        coords_z = np.asarray(coords_z, dtype=np.float32).reshape(-1, 1)
        if coords_z.shape[0] != N:
            raise ValueError(f"coords_z length mismatch: expect {N}, got {coords_z.shape[0]}")
        spatial = np.column_stack((coords_xy, coords_z))
    expr = np.asarray(expr_features, dtype=np.float32)
    morph = np.asarray(morph_features, dtype=np.float32)
    for name, block in (("coordinates", spatial), ("expr_features", expr), ("morph_features", morph)):
        if block.ndim != 2 or block.shape[0] != N or not np.isfinite(block).all():
            raise ValueError(f"{name} must be a finite matrix with {N} rows")
    weights = np.asarray(modality_weights, dtype=np.float64)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
        raise ValueError(
            "modality_weights must contain three nonnegative finite weights, at least one positive"
        )
    if int(expr_pca_dim) < 1:
        raise ValueError("expr_pca_dim must be positive")
    if N <= 1:
        return np.zeros(N, dtype=np.int64), [np.arange(N, dtype=np.int64)] if N else []

    pcs = _expression_pcs(expr, expr_pca_dim, seed) if weights[1] else expr[:, :0]
    Xn = np.concatenate(
        [_balanced_block(block, w) for block, w in zip((spatial, pcs, morph), weights)], axis=1
    )
    if Xn.shape[1] == 0:
        return np.zeros(N, dtype=np.int64), [np.arange(N, dtype=np.int64)]

    # build adjacency once (used by smoothing / connectivity)
    adj = _build_spatial_adj(
        spatial,
        knn_k=knn_k,
        max_edge_dist_px=max_edge_dist_px,
        knn_workers=knn_workers,
    )

    # -------- choose K candidates --------
    if fixed_k is not None:
        K_candidates = [int(fixed_k)]
    elif k_range is not None:
        kmin, kmax = int(k_range[0]), int(k_range[1])
        if kmax < kmin:
            kmin, kmax = kmax, kmin
        kmin = max(2, kmin)
        kmax = max(2, kmax)
        kmax = min(kmax, max(2, N - 1))
        K_candidates = list(range(kmin, kmax + 1))
    else:
        # (legacy) candidate K derived from neighborhood size
        if candidate_cells_per_cluster is None:
            base = max(5, int(target_size))
            cells_list = [
                max(5, int(round(base * 0.6))),
                max(5, int(round(base * 0.8))),
                base,
                int(round(base * 1.25)),
                int(round(base * 1.6)),
                int(round(base * 2.0)),
            ]
        else:
            cells_list = [max(2, int(x)) for x in candidate_cells_per_cluster]
        cells_list = sorted({int(x) for x in cells_list if int(x) >= 2})
        K_candidates = sorted({max(2, min(N - 1, int(round(N / float(c))))) for c in cells_list})
        K_candidates = [k for k in K_candidates if 2 <= k <= min(N - 1, 2048)]
        if not K_candidates:
            K_candidates = [max(2, min(N - 1, int(round(N / max(target_size, 2)))))]

    # dedup + guard
    K_candidates = sorted({int(k) for k in K_candidates if 2 <= int(k) <= max(2, N - 1)})
    if not K_candidates:
        K_candidates = [max(2, min(N - 1, 4))]

    best = {"db": float("inf"), "labels": None, "centers": None, "K": None}

    for K in K_candidates:
        labels, centers = _kmeans_lloyd(Xn, K=int(K), iters=int(kmeans_iters), seed=int(seed))
        db = _davies_bouldin_index(Xn, labels, centers)

        # penalty: too many tiny clusters usually indicates over-splitting
        counts = np.bincount(labels, minlength=int(K)).astype(np.int64)
        tiny = float(np.mean(counts < 3))
        score = float(db + 0.25 * tiny)

        if score < best["db"]:
            best = {"db": score, "labels": labels, "centers": centers, "K": int(K)}

    labels_best = best["labels"]
    if labels_best is None:
        raise RuntimeError("k-means failed to produce clustering.")

    # -------- smooth to reduce scattered labels --------
    labels_best = _spatial_majority_smooth(labels_best, adj, iters=int(smooth_iters))

    if enforce_connectivity:
        # NOTE: may increase the number of clusters, so default is False
        cluster_id, members = _split_by_connectivity(labels_best, adj)
        return cluster_id.astype(np.int64), members

    # build members WITHOUT splitting, but ensure cluster_id is contiguous: 0..K-1
    cluster_id_raw = labels_best.astype(np.int64)

    uniq = np.unique(cluster_id_raw).astype(np.int64)
    # remap old labels -> 0..K-1
    remap = {int(old): int(new) for new, old in enumerate(uniq.tolist())}

    cluster_id = np.empty_like(cluster_id_raw)
    for old, new in remap.items():
        cluster_id[cluster_id_raw == old] = new

    K = int(len(uniq))
    members: list[np.ndarray] = []
    for k in range(K):
        idx = np.nonzero(cluster_id == k)[0].astype(np.int64)
        members.append(idx)

    return cluster_id.astype(np.int64), members
