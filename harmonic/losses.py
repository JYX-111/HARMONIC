"""Three-term self-supervision on retained ligand–receptor interactions."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .models import EdgeAwareEncoder


@torch.no_grad()
def build_cmi_target(
    I1: torch.Tensor,
    I2: torch.Tensor,
    I3: torch.Tensor,
) -> torch.Tensor:
    """Average sigmoid(z-score) terms over channels, standardizing each on the full graph."""
    if I1.ndim != 1 or I1.shape != I2.shape or I1.shape != I3.shape:
        raise ValueError("Expected three aligned one-dimensional CMI tensors.")

    # Keep targets independent of the encoder's trainable alpha, beta and gamma.
    # Accumulate one channel at a time to avoid stacking full-graph tensors.
    target = torch.zeros_like(I1, dtype=torch.float32)
    if target.numel():
        for term in (I1, I2, I3):
            target.add_(EdgeAwareEncoder._sigmoid_zscore(term), alpha=1.0 / 3.0)
    return target


def bpr_ranking_loss(pos_logit: torch.Tensor, neg_logit: torch.Tensor) -> torch.Tensor:
    return F.softplus(-(pos_logit - neg_logit)).mean()


def sample_rank_pairs_same_src(
    edge_index: torch.Tensor,
    target: torch.Tensor,
    num_pairs: int,
    device: torch.device,
    max_tries: int = 10,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Sample unequal targets for two retained edges from the same sender."""
    E = int(edge_index.size(1))
    if E <= 1 or num_pairs <= 0:
        return None, None

    src = edge_index[0].long()
    w0 = target

    pos_list = []
    neg_list = []

    need = num_pairs
    for _ in range(max_tries):
        e1 = torch.randint(0, E, (need * 2,), device=device)
        e2 = torch.randint(0, E, (need * 2,), device=device)

        same = (src[e1] == src[e2]) & (e1 != e2)
        if same.sum() == 0:
            continue

        e1 = e1[same]
        e2 = e2[same]

        better = w0[e1] > w0[e2]
        worse = w0[e1] < w0[e2]
        valid = better | worse
        if valid.sum() == 0:
            continue

        e1v = e1[valid]
        e2v = e2[valid]
        betterv = better[valid]

        pos = torch.where(betterv, e1v, e2v)
        neg = torch.where(betterv, e2v, e1v)

        pos_list.append(pos)
        neg_list.append(neg)

        got = sum(x.numel() for x in pos_list)
        if got >= num_pairs:
            break

        need = num_pairs - got

    if len(pos_list) == 0:
        return None, None

    pos_idx = torch.cat(pos_list, dim=0)[:num_pairs]
    neg_idx = torch.cat(neg_list, dim=0)[:num_pairs]
    return pos_idx, neg_idx


def _retained_indices(n: int, draws: int, device: torch.device) -> torch.Tensor:
    if n < 1:
        raise ValueError("No candidate LR edges available for training.")
    mask = torch.ones(n, dtype=torch.bool, device=device)
    mask[torch.randint(n, (draws,), device=device)] = False
    # Repeated masking draws may cover a whole small graph. Keep one real edge.
    if not mask.any():
        mask[torch.randint(n, (1,), device=device)] = True
    return mask.nonzero(as_tuple=True)[0]


def _retained_mse(decoder, z, ei, ea, target, chunk_size, *, detach_encoder=False):
    """One global mean and one backward through the shared edge/node graph.

    Checkpoint only the decoder chunks. Recompute their activations on backward
    without renormalizing the three dependency channels inside each chunk.
    """
    n = ei.size(1)
    if n == 0 or chunk_size < 1:
        raise ValueError("Retained edges and decoder chunk size must both be positive.")
    if detach_encoder:
        z, ea = z.detach(), ea.detach()

    def block(states, edges, features, expected):
        pred = decoder(states, edges, features).sigmoid()
        return F.mse_loss(pred, expected, reduction="sum")

    if n <= chunk_size:
        return block(z, ei, ea, target) / n
    total = z.new_zeros(())
    for start in range(0, n, chunk_size):
        span = slice(start, start + chunk_size)
        total = total + checkpoint(block, z, ei[:, span], ea[span], target[span], use_reentrant=False)
    return total / n
