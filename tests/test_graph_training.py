"""Exercise graph training without requiring a pretrained histology encoder."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from harmonic import pipeline
from harmonic.losses import build_cmi_target
from harmonic.models import EdgeDecoder


class GraphTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.ei = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4], [1, 2, 3, 2, 3, 4, 3, 4, 1, 2, 1, 2]])
        self.ea = torch.rand(12, 3)
        self.ea[:, 2] = torch.arange(12) % 3
        self.terms = [torch.randn(12) for _ in range(3)]

    def test_three_term_target_and_single_term_removal(self):
        terms = [term.clone().requires_grad_() for term in self.terms]
        target = build_cmi_target(*terms)
        self.assertFalse(target.requires_grad)
        self.assertTrue(((target > 0) & (target < 1)).all())
        normalized = [((x - x.mean()) / (x.std(unbiased=False) + 1e-6)).sigmoid() for x in self.terms]
        torch.testing.assert_close(target, sum(normalized) / 3)
        for k in range(3):
            with self.subTest(channel=k):
                changed = list(self.terms)
                changed[k] = torch.zeros_like(changed[k])
                reduced = build_cmi_target(*changed)
                self.assertGreater(reduced.std().item(), 0)
                self.assertFalse(torch.allclose(reduced, target))
                torch.testing.assert_close(reduced, target + (0.5 - normalized[k]) / 3)

    def test_target_is_invariant_to_channel_order(self):
        target = build_cmi_target(*self.terms)
        torch.testing.assert_close(target, build_cmi_target(*reversed(self.terms)))

    def test_chunked_decoder_matches_full_loss_and_gradients(self):
        decoder = EdgeDecoder(node_dim=8, lr_vocab=3, dropout=0.0, use_cmi=True)
        z = torch.randn(5, 8, requires_grad=True)
        attr = torch.rand(12, 6, requires_grad=True)
        target = self.terms[0].sigmoid()

        def run(size):
            loss = pipeline._retained_mse(decoder, z, self.ei, attr, target, size)
            return (loss, *torch.autograd.grad(loss, (z, attr, *decoder.parameters())))

        for a, b in zip(run(5), run(12)):
            torch.testing.assert_close(a, b)

    def test_sampled_training_routes_targets_and_gradients(self):
        cfg = {
            "model": {"hidden_dim": 16, "out_dim": 8, "num_layers": 2, "num_heads": 2, "dropout": 0.0},
            "train": {"epochs": 1},
            "ssl": {
                "train_edge_threshold": 9,
                "cons_edge_threshold": 5,
                "num_rank_pairs": 4,
                "beta_rank": 0.1,
                "gamma_cons": 1.0,
                "mask_weight": 1.0,
                "dec_chunk_size": 3,
                "dec_dropout": 0.0,
            },
        }
        pack = {
            "sample": {},
            "context_cpu": (torch.randn(5, 4), torch.randn(5, 4)),
            "expr_log_cpu": torch.randn(5, 6),
            "coords_cpu": torch.randn(5, 2),
            "morph_feat_cpu": torch.randn(5, 12),
        }
        channels = torch.stack(self.terms)
        z = (channels - channels.mean(1, keepdim=True)) / (
            channels.std(1, unbiased=False, keepdim=True) + 1e-6
        )
        target = z.sigmoid().mean(0)

        def check_targets(ei, actual, n, device):
            ids = [(self.ei.T == edge).all(dim=1).nonzero().item() for edge in ei.T]
            self.assertEqual(len(set(ids)), 9)
            torch.testing.assert_close(actual, target[ids])
            # No auxiliary gradient. The new attention still has to learn from MSE.
            return None, None

        with (
            patch.object(pipeline, "sample_rank_pairs_same_src", side_effect=check_targets) as rank,
            patch.object(pipeline, "_retained_mse", wraps=pipeline._retained_mse) as mse,
        ):
            trained, scores, _ = pipeline.train_and_infer_one_run(
                cfg, 7, pack, self.ei, self.ea, *self.terms, 3, torch.device("cpu")
            )
        rank.assert_called_once()
        mse.assert_called_once()
        torch.testing.assert_close(mse.call_args.args[2], rank.call_args.args[0])
        torch.testing.assert_close(mse.call_args.args[4], rank.call_args.args[1])
        model = trained["encoder"]
        for w in (model.endpoint_projection.weight, model.layers[-1].edge_attention.qkv.weight):
            self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(w.grad.abs().sum().item(), 0)
        self.assertEqual(scores.shape, (12,))
        self.assertTrue(np.isfinite(scores).all())

    def test_one_edge_remains_after_masking(self):
        ids = pipeline._retained_indices(1, 2048, torch.device("cpu"))
        self.assertEqual(ids.tolist(), [0])

    def test_cache_changes_with_equal_shape_inputs(self):
        sample = {
            "cell_ids": [1, 2],
            "coords": torch.rand(2, 2),
            "expr_log": torch.ones(2, 4),
            "lr_pairs": {"pairs_kept": []},
            "edge_index": self.ei,
            "edge_attr": self.ea,
            "precomputed_cluster_id": np.arange(2),
            "morph_feat_cpu": torch.ones(2, 12),
            "he": np.zeros((4, 4, 3), dtype=np.uint8),
        }

        def key():
            return pipeline.cmi_cache_path({"output": {"out_dir": "."}}, "sample", sample, "")

        previous = key()
        for name in ("coords", "expr_log", "morph_feat_cpu", "he", "precomputed_cluster_id"):
            sample[name][0] += 1
            self.assertNotEqual(key(), previous, name)
            previous = key()


if __name__ == "__main__":
    unittest.main()
