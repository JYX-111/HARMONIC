"""Window tests exercise the actual RGB crops without downloading model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from harmonic.cmi import CMIGraphBuilder
from harmonic.config import load_config
from harmonic.histology import LocalReceiverMask, _crop_square_rgb
from harmonic.pipeline import cmi_cache_path


class CropProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.widths = []
        self.centres = []
        self.neighbours = []

    def forward(self, x, amp=True):
        w = x.size(1)
        assert x.size(2) == w
        self.widths.append(w)
        self.centres.append(x[:, w // 2, w // 2, 0].tolist())
        self.neighbours.append([int(x[0, w // 2, w // 2 - 4, 0]), int(x[1, w // 2, w // 2 + 4, 0])])
        return torch.stack([x[:, w // 2, w // 2, 0], x[:, 0, 0, 1]], dim=1).float() / 255


class LocalContextTest(unittest.TestCase):
    def setUp(self):
        self.encoder = CropProbe()
        self.builder = CMIGraphBuilder(
            self.encoder,
            enc_out_dim=2,
            extra_he_dim=1,
            device="cpu",
            z_proj_dim=2,
            h_proj_dim=2,
            return_debug=True,
        )
        self.s = dict(
            he=np.zeros((512, 512, 3), dtype=np.uint8),
            coords=torch.tensor([[260.0, 256.0], [256.0, 256.0]]),
            gene_names=["L", "R"],
            expr_log=torch.tensor([[1.0, 2.0], [2.0, 1.0]]),
            lr_pairs={"pairs_kept": [dict(pair_id=0, ligand_parts=["L"], receptor_parts=["R"])]},
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_attr=torch.zeros(2, 3),
            morph_feat_cpu=torch.tensor([[0.1], [0.2]]),
            cell_ids=[1, 2],
            precomputed_cluster_id=np.arange(2),
            precomputed_cluster_members=[np.array([0]), np.array([1])],
        )
        self.s["he"][256, [260, 256], 0] = [55, 77]
        self.s["mask"] = np.zeros((512, 512), dtype=np.int32)
        self.s["mask"][256, [260, 256]] = [1, 2]
        self.s["morph_feat"] = self.s["morph_feat_cpu"]

    def test_configured_window_and_cache(self):
        cfg = load_config(Path(__file__).parents[1] / "configs/config_ccc.yaml")
        mpp = cfg["dataset"]["mpp"]
        with TemporaryDirectory() as d:
            path = str(Path(d) / "mosaic.npy")
            mosaic = np.zeros((2048, 2048, 3), dtype=np.uint8)
            mosaic[768:1280, 768:1280] = self.s["he"]
            mosaic[774, 774:779, 1] = 200  # Seen only at the corner of the 500-pixel window.
            np.save(path, mosaic)

            def run():
                sizes = {
                    k: cfg["cmi"][k]
                    for k in ("local_um", "global_um", "node_patch_um", "exclude_target_cell")
                }
                return self.builder(self.s, mpp=mpp, global_he_path=path, **sizes)

            key = cmi_cache_path(cfg, "s", self.s, path)
            first = run()
            self.assertEqual(self.encoder.widths, [160, 500, 2000])
            self.assertEqual(self.encoder.centres, [[55, 77], [0, 0], [55, 77]])
            self.assertEqual(self.encoder.neighbours, [[77, 55]] * 3)
            self.s["mask"][255, 260] = 1
            self.assertNotEqual(key, cmi_cache_path(cfg, "s", self.s, path))
            self.s["mask"][255, 260] = 0
            cfg["cmi"]["exclude_target_cell"] = False
            self.assertNotEqual(key, cmi_cache_path(cfg, "s", self.s, path))
            unmasked = run()
            self.assertEqual(self.encoder.centres[-3:], [[55, 77]] * 3)
            torch.testing.assert_close(first["global_context"], unmasked["global_context"])
            torch.testing.assert_close(first["debug"]["h_low"], unmasked["debug"]["h_low"])
            self.assertFalse(torch.allclose(first["local_context"], unmasked["local_context"]))
            cfg["cmi"]["exclude_target_cell"] = True
            cfg["cmi"]["local_um"] = 125.0
            self.assertNotEqual(key, cmi_cache_path(cfg, "s", self.s, path))
            second = run()
            self.assertEqual(self.encoder.widths[-3:], [160, 250, 2000])
            self.assertFalse(torch.allclose(first["local_context"], second["local_context"]))
            torch.testing.assert_close(first["global_context"], second["global_context"])
            torch.testing.assert_close(first["debug"]["h_low"], second["debug"]["h_low"])
            for key in ("I1", "I2", "I3"):
                self.assertTrue(torch.isfinite(first[key]).all())

    def test_per_slice_mosaics(self):
        self.s["node_slice_offset"] = torch.tensor([1, 0])
        tiles = {k: self.s["he"].copy() for k in (0, 1)}
        tiles[1][256, 260, 0] = 111
        self.s["he_by_slice_offset"] = tiles
        self.s["cell_ids"] = ["7", "7"]
        self.s["mask_by_slice_offset"] = {
            k: np.where(self.s["mask"] == 2 - k, 7, 9) * (self.s["mask"] != 0) for k in (0, 1)
        }
        self.s["global_he_by_slice_offset"] = {
            k: np.pad(tile, ((n, n), (n, n), (0, 0))) for k, tile in tiles.items() for n in [20 + 8 * k]
        }
        self.builder(self.s, mpp=1.0, node_patch_um=40.0, local_um=120.0, global_um=400.0)
        self.assertEqual(self.encoder.widths, [40, 120, 400])
        self.assertEqual(self.encoder.centres, [[111, 77], [0, 0], [111, 77]])
        self.assertEqual(self.encoder.neighbours[1], [77, 55])
        self.assertEqual(tiles[1][256, 260, 0], 111)

    def test_local_window_crosses_tile_boundaries(self):
        self.s["coords"][:] = torch.tensor([[1.0, 256.0], [256.0, 256.0]])
        self.s["mask"][256, 260] = 0
        self.s["mask"][256, 1] = 1
        with TemporaryDirectory() as d:
            for name, fill in [("1_1", 30), ("0_1", 180)]:
                tile = Path(d) / name
                tile.mkdir()
                np.save(tile / "HE.npy", np.full_like(self.s["he"], fill))
            self.s["paths"] = {"sample_dir": str(Path(d) / "1_1")}
            self.s["he"].fill(30)
            self.s["morph_feat_cpu"].zero_()
            result = self.builder(self.s, local_patch_size_px=50, global_patch_size_px=250)
            self.assertEqual(self.encoder.widths, [160, 50, 250])
            self.assertFalse(torch.allclose(*result["local_context"].unbind(0)))

    def test_irregular_mask_reflection_and_background(self):
        he = np.full((9, 9, 3), [17, 32, 84], dtype=np.uint8)
        labels = np.zeros(he.shape[:2], dtype=np.int32)
        labels[1:4, 1] = 13
        labels[1, 2] = 13
        labels[2:6, 2:5] = 42
        he[labels == 13] = [77, 35, 67]
        he[labels == 42] = [111, 120, 88]
        source = he.copy()
        fn = LocalReceiverMask(["13"], [0], {0: labels}, {0: he}, {0: he})
        actual = fn(_crop_square_rgb(he, 1.0, 1.0, 12), 0, 0, 1.0, 1.0)
        source[labels == 13] = [17, 32, 84]
        np.testing.assert_array_equal(actual, _crop_square_rgb(source, 1.0, 1.0, 12))
        self.assertTrue(np.all(he[labels == 13] == [77, 35, 67]))

    def test_synthetic_copies_only(self):
        mask = np.zeros((6, 6), dtype=np.uint8)
        mask[3, 3] = 3
        tile = np.full((6, 6, 3), 73, dtype=np.uint8)
        tile[3, 3] = 210
        mosaic = np.tile(tile, (3, 3, 1))
        fn = LocalReceiverMask([3], [0], {0: mask}, {0: tile}, {0: mosaic}, [(0, 6)])
        output = fn(mosaic, 0, 0, 9, 9)
        self.assertEqual(output[9, [3, 9, 15], 0].tolist(), [73, 73, 210])
        self.assertEqual(mosaic[9, [3, 9, 15], 0].tolist(), [210] * 3)

    def test_invalid_mask_cannot_silently_unmask(self):
        he = self.s["he"]
        for ids, masks in [
            ([0], {0: self.s["mask"]}),
            (["a"], {0: self.s["mask"]}),
            ([1], {}),
            ([1], {0: self.s["mask"][:20]}),
            ([3, 3], {0: self.s["mask"]}),
        ]:
            with self.assertRaises(ValueError):
                LocalReceiverMask(ids, [0] * len(ids), masks, {0: he}, {0: he})
        fn = LocalReceiverMask([11], [0], {0: self.s["mask"]}, {0: he}, {0: he})
        with self.assertRaisesRegex(ValueError, "no instance pixels"):
            fn(he, 0, 0, 256, 256)

    def test_invalid_local_width(self):
        for width in (0, -10, float("nan"), 1100):
            with self.assertRaises(ValueError):
                self.builder(self.s, local_um=width)
        self.assertFalse(self.encoder.widths)
