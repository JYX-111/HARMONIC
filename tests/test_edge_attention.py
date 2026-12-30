"""CPU-only checks of directed, receiver-local attention (no pretrained weights)."""

import os
import unittest
from unittest.mock import patch

import torch

from harmonic.models import EdgeAwareEncoder, IncomingEdgeAttention, NodeFeatureEncoder, STGeneMLP


class TestEdgeAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(63)
        self.x = torch.randn(9, 11)
        # Two LR identities for 0->3, a singleton at 7, and unequal in-degrees.
        self.index = torch.tensor(
            [
                [0, 2, 0, 5, 4, 8, 1, 6, 5, 3, 3, 0, 2],
                [3, 4, 3, 3, 7, 4, 4, 1, 1, 1, 8, 8, 4],
            ]
        )
        self.attrs = torch.rand(self.index.size(1), 6)
        self.attrs[:, 2] = torch.arange(len(self.attrs)) % 5
        self.context = (torch.randn(9, 3), torch.randn(9, 3))

    @staticmethod
    def encoder(layers=1, context_dim=3):
        return EdgeAwareEncoder(11, 16, 8, layers, 2, 5, 4, 12, 8, 0.0, context_dim=context_dim)

    def test_excludes_only_self_and_padding(self):
        attn = IncomingEdgeAttention(4, 2)
        # Zero query/key logits produce the exact uniform mean of OTHER values.
        with torch.no_grad():
            attn.qkv.weight.zero_()
            attn.qkv.weight[-4:].copy_(torch.eye(4))
            attn.output.weight.copy_(torch.eye(4))
        u = torch.randn(2, 3, 4)
        valid = torch.tensor([[True, True, True], [True, True, False]])
        out = attn(u, valid)
        torch.testing.assert_close(out[0], u[0] + (u[0].sum(0) - u[0]) / 2)
        torch.testing.assert_close(out[1, :2], u[1, :2] + u[1, :2].flip(0))
        torch.testing.assert_close(attn(u[:, :1], valid[:, :1]), u[:, :1])

    def test_score_has_edge_neighbors_and_both_endpoint_and_context_paths(self):
        model = self.encoder()
        x, ea = self.x.requires_grad_(), self.attrs.requires_grad_()
        local, global_ = (t.requires_grad_() for t in self.context)
        _, logits = model(x, self.index, ea, 120, True, 10, 1, True, context=(local, global_))
        # A different LR at the same endpoints can influence this edge.
        grad = torch.autograd.grad(logits[0].sum(), ea, retain_graph=True)[0]
        self.assertGreater(float(grad[2, 3:].abs().sum()), 0)
        self.assertEqual(float(grad[self.index[1] != 3].abs().sum()), 0)
        # A singleton must not lose its evidence to receiver-wise centering.
        logits[4].sum().backward()
        for block in (x.grad[4], x.grad[7], local.grad[7], global_.grad[7]):
            self.assertGreater(float(block.abs().sum()), 0)
        self.assertEqual(float(local.grad[4].abs().sum()), 0)

    def test_chunking_permutation_and_backward(self):
        model = self.encoder(layers=2)
        self.assertIsNone(model.layers[0].edge_attention)
        results = []
        for limit, order in [(100000, torch.arange(len(self.attrs))), (2, torch.randperm(len(self.attrs)))]:
            model.zero_grad(set_to_none=True)
            with patch.dict(os.environ, CCC_ATTN_CHUNK=str(limit), CCC_EDGE_ATTN_ELEMENTS=str(limit)):
                ea = model.compose_edge_attr6(self.attrs[:, :3], *self.attrs[:, 3:].unbind(1))
                z, scores = model(
                    self.x, self.index[:, order], ea[order], 120, True, 10, 1, True, context=self.context
                )
                # No direct loss on logits. Neighbor updates must reach the node states.
                z.square().mean().backward()
                grads = [p.grad for p in model.parameters()]
                for grad in grads:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                qkv = model.layers[-1].edge_attention.qkv.weight.grad
                for grad in (*qkv.chunk(3), model.alpha.grad, model.beta.grad, model.gamma.grad):
                    self.assertGreater(float(grad.abs().sum()), 0)
                results.append((z.detach(), scores.detach()[order.argsort()], *grads))
        for actual, expected in zip(*results):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_empty_graph_and_explicit_context_modes(self):
        model = self.encoder(context_dim=0)
        z, e = model(self.x, self.index[:, :0], self.attrs[:0], 120, True, 10, 1, True)
        self.assertEqual(tuple(e.shape), (0, 2))
        self.assertEqual(tuple(z.shape), (len(self.x), 8))
        with self.assertRaises(ValueError):
            self.encoder()(self.x, self.index, self.attrs, 120, True, 10, 1)

    def test_st_dropout_follows_eval_mode(self):
        # Skip construction of the independent pathology foundation model.
        node = NodeFeatureEncoder.__new__(NodeFeatureEncoder)
        torch.nn.Module.__init__(node)
        node.device = torch.device("cpu")
        node.st_mlp = STGeneMLP(11, 8, 4, dropout=0.75)
        node.eval()
        a = node._embed_st(self.x, st_batch_size=4)
        b = node._embed_st(self.x, st_batch_size=4)
        torch.testing.assert_close(a, b)
        self.assertFalse(node.st_mlp.training)


if __name__ == "__main__":
    unittest.main()
