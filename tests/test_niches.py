"""Small CPU checks for multimodal niches without histology model downloads."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from harmonic.cmi import CMIGraphBuilder
from harmonic.niches import _balanced_block, _build_spatial_adj, build_small_spatial_clusters


class TestNiches(unittest.TestCase):
    def test_equal_expression_totals_and_morphology_each_separate_cells(self):
        expr = np.repeat([[2, 0], [0, 2]], 4, axis=0)
        morph = np.zeros((8, 12))
        morph[::2, 3] = 1
        for weights, group in [((0, 1, 0), expr[:, 0]), ((0, 0, 1), morph[:, 3])]:
            labels, _ = build_small_spatial_clusters(
                np.zeros((8, 2)),
                expr_features=expr,
                morph_features=morph,
                modality_weights=weights,
                fixed_k=2,
                smooth_iters=0,
            )
            np.testing.assert_array_equal(labels == labels[0], group == group[0])

    def test_balance_and_repeatability(self):
        rng = np.random.default_rng(23)
        blocks = [rng.normal(size=(50, width)) for width in (2, 36, 12)]
        for block in blocks:
            self.assertAlmostEqual(float(_balanced_block(block, 1).var(axis=0).sum()), 1.0, places=5)
        args = dict(
            coords_xy=blocks[0],
            expr_features=blocks[1],
            morph_features=blocks[2],
            seed=7,
            expr_pca_dim=8,
            smooth_iters=0,
        )
        labels, groups = build_small_spatial_clusters(**args)
        np.testing.assert_array_equal(labels, build_small_spatial_clusters(**args)[0])
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(50))

    def test_constant_and_tiny_samples(self):
        for n in (0, 1, 2, 6):
            labels, groups = build_small_spatial_clusters(
                np.zeros((n, 2)), expr_features=np.ones((n, 3)), morph_features=np.zeros((n, 12))
            )
            np.testing.assert_array_equal(labels, np.zeros(n, dtype=int))
            self.assertEqual(len(groups), int(n > 0))

    def test_spatial_votes_once_per_neighbor_and_slice_depth(self):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 200]])
        self.assertEqual(_build_spatial_adj(xyz, knn_k=2, max_edge_dist_px=120), [[1], [0], []])

    def test_builder_returns_both_original_projections_and_niches(self):
        n = 8
        ids = torch.arange(n)
        sample = {
            "he": np.zeros((8, 8, 3), dtype=np.uint8),
            "mask": np.zeros((8, 8)),
            "coords": torch.zeros(n, 2),
            "node_slice_offset": ids // 4,
            "volume3d": {"interslice_px": 200, "use_z_in_clustering": True},
            "expr_log": torch.ones(n, 2),
            "gene_names": ["L", "R"],
            "lr_pairs": {"pairs_kept": [{"pair_id": 0, "ligand_parts": ["L"], "receptor_parts": ["R"]}]},
            "edge_index": torch.stack((ids, ids.roll(1))),
            "edge_attr": torch.zeros(n, 3),
            "morph_feat_cpu": torch.zeros(n, 12),
            "morph_feat": torch.zeros(n, 12),
        }
        builder = CMIGraphBuilder(
            torch.nn.Identity(),
            enc_out_dim=2,
            extra_he_dim=12,
            device="cpu",
            z_proj_dim=2,
            h_proj_dim=2,
            return_debug=True,
        )
        local = torch.stack((ids, ids**2), dim=1).float()
        with (
            patch("harmonic.cmi.compute_z_only_allcells", side_effect=[local * 0, local, local.flip(0)] * 2),
            patch("harmonic.cmi.load_global_he_image", return_value=sample["he"]),
        ):
            for enabled in (True, False):
                sample["volume3d"]["use_z_in_clustering"] = enabled
                result = builder(
                    sample,
                    global_he_path="mock",
                    local_patch_size_px=4,
                    global_patch_size_px=8,
                    exclude_target_cell=False,
                )
                self.assertEqual(len(np.unique(result["cluster_id"])), 2 if enabled else 1)
                for key, raw in (("local_context", "l_low"), ("global_context", "g_low")):
                    torch.testing.assert_close(result[key], result["debug"][raw])
                    self.assertEqual(result[key].shape, (n, 2))
                self.assertFalse(torch.allclose(result["local_context"], result["debug"]["l_tilde"]))


if __name__ == "__main__":
    unittest.main()
