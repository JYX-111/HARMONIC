"""Check cell identity, spatial registration and graph construction on small samples."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from harmonic.dataset import CCCGraphDataset, build_two_slice_volume_sample
from harmonic.morphology import compute_cell_morph_features


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = self.root / "tile"
        self.sample.mkdir()
        self.h5ad = self.sample / "tile.h5ad"
        (self.root / "lr_pairs.csv").write_text("ligand,receptor\nL,R\n", encoding="utf8")
        np.save(self.sample / "HE.npy", np.zeros((16, 22, 3), dtype=np.uint8))
        mask = np.zeros((16, 22), dtype=np.int32)
        mask[3:6, 2:4] = 7
        mask[6:8, 7:9] = 2
        mask[9:12, 18:21] = 9
        np.save(self.sample / "mask.npy", mask)
        self.ids = [7, 2, 9]
        self.coords = np.array([[3, 4], [8, 7], [19, 10]], dtype=np.float32)
        self.counts = np.array([[10, 0], [1, 8], [4, 0]])
        self.adata = ad.AnnData(
            X=sparse.csr_matrix(self.counts),
            obs=pd.DataFrame({"cell_type": ["A", "B", "A"]}, index=["7", "2", "9"]),
            var=pd.DataFrame(index=["L", "R"]),
            obsm={"spatial": self.coords},
        )

    def load(self, *, mmap_he=True):
        return CCCGraphDataset(self.root, sample_id="tile", neighborhood_um=4, mpp=0.5, mmap_he=mmap_he)[0]

    def write_csv(self):
        (self.sample / "old_data.csv").write_text("ID,L,R\n7,10,0\n2,1,8\n9,4,0\n", encoding="utf8")
        (self.sample / "old_meta.csv").write_text(
            "ID,X,Y,cell_type\n9,19,10,A\n2,8,7,B\n7,3,4,A\nTotal,,,\n", encoding="utf8"
        )

    def test_csv_h5ad_same_graph(self):
        self.write_csv()
        legacy = self.load()
        self.adata.write_h5ad(self.h5ad)
        cells = self.load()
        self.assertEqual(Path(cells["paths"]["data_path"]), self.h5ad)
        self.assertEqual(cells["edge_index"].tolist(), [[0], [1]])
        for name in ("cell_ids", "mask_ids", "gene_names", "cell_types"):
            self.assertEqual(cells[name], legacy[name])
        for name in ("expr_raw", "expr_log", "coords", "active_mask", "edge_index", "edge_attr"):
            torch.testing.assert_close(cells[name], legacy[name], rtol=0, atol=0)

    def test_embedded_instance_mask_matches_separate_file(self):
        self.adata.write_h5ad(self.h5ad)
        original = self.load(mmap_he=False)
        self.adata.uns["instance_mask"] = original["mask"]
        self.adata.write_h5ad(self.h5ad, compression="gzip")
        (self.sample / "mask.npy").unlink()
        sample = self.load()
        self.assertEqual(Path(sample["paths"]["mask_path"]), self.h5ad)
        np.testing.assert_array_equal(sample["mask"], original["mask"])
        for key in ("coords", "expr_log", "edge_index", "edge_attr"):
            torch.testing.assert_close(sample[key], original[key], rtol=0, atol=0)
        self.assertEqual(set(self.sample.iterdir()), {self.h5ad, self.sample / "HE.npy"})

    def test_missing_or_misaligned_instance_mask(self):
        (self.sample / "mask.npy").unlink()
        self.adata.write_h5ad(self.h5ad)
        with self.assertRaisesRegex(FileNotFoundError, "instance_mask"):
            self.load()
        self.adata.uns["instance_mask"] = np.zeros((22, 16), dtype=np.uint16)
        self.adata.write_h5ad(self.h5ad)
        with self.assertRaisesRegex(ValueError, "height and width"):
            self.load()

    def test_example_normalization_requires_unchanged_expression(self):
        self.adata.write_h5ad(self.h5ad)
        expected = self.load()["expr_log"]
        self.adata.layers["harmonic_log1p_quantile"] = expected.numpy()
        self.adata.uns["harmonic_X_sha256"] = hashlib.sha256(self.counts.astype("<f4")).hexdigest()
        self.adata.write_h5ad(self.h5ad)
        with patch("harmonic.dataset._quantile_normalize_rows", side_effect=AssertionError):
            torch.testing.assert_close(self.load()["expr_log"], expected)
        self.adata.X[0, 0] = 50
        self.adata.write_h5ad(self.h5ad)
        self.assertFalse(torch.equal(self.load()["expr_log"], expected))

    def test_barcodes_and_instance_labels_remain_separate(self):
        names = ["AAAC-1", "cell_02", "0009"]
        self.adata.obs_names = names
        self.adata.obs["mask_id"] = self.ids
        self.adata.obs["ID"] = ["other"] * 3
        self.adata.obs["X"] = self.adata.obs["Y"] = 0
        self.adata.write_h5ad(self.h5ad)
        cells = self.load()
        self.assertEqual(cells["cell_ids"], names)
        self.assertEqual(cells["mask_ids"], self.ids)
        np.testing.assert_array_equal(cells["coords"].numpy(), self.coords)
        features, _ = compute_cell_morph_features(cells["mask"], cells["mask_ids"], standardize=False)
        np.testing.assert_array_equal(features[:, 0], [6, 4, 9])
        merged = build_two_slice_volume_sample(
            cells,
            cells,
            current_slice_id="a",
            next_slice_id="b",
            current_output_id="pair",
            neighborhood_px=8,
            interslice_px=1,
        )
        self.assertEqual(merged["cell_ids"], names * 2)
        self.assertEqual(merged["mask_ids"], self.ids * 2)
        self.assertEqual(merged["node_slice_offset"].tolist(), [0, 0, 0, 1, 1, 1])

    def test_virtual_cells_leave_the_sample_directory_untouched(self):
        self.adata.write_h5ad(self.h5ad)
        before = set(self.sample.iterdir())
        grouped = CCCGraphDataset(
            self.root, sample_id="tile", cell_aggregation_enabled=True, cells_per_virtual_cell=3
        )[0]
        self.assertTrue(grouped["is_virtual_cells"])
        self.assertEqual(grouped["virtual_cell_info"]["num_original_cells"], 3)
        self.assertEqual(set(self.sample.iterdir()), before)
        self.assertEqual(self.load()["mask_ids"], self.ids)

    def test_missing_lr_metadata_stays_empty(self):
        self.adata.write_h5ad(self.h5ad)
        (self.root / "lr_pairs.csv").write_text("ligand,receptor,pathway,type\nL,R,,\n", encoding="utf8")
        lr = self.load()["lr_pairs"]["pairs_kept"][0]
        self.assertEqual((lr["pathway"], lr["mechanism"]), ("", ""))

    def test_invalid_labels_fail_without_dropping_barcodes(self):
        self.adata.obs_names = ["7", "2", "barcode"]
        for invalid in (None, [7, 7, 9], [7, 0, 9], [7, 2.5, 9]):
            with self.subTest(invalid=invalid):
                if invalid is not None:
                    self.adata.obs["mask_id"] = invalid
                self.adata.write_h5ad(self.h5ad)
                with self.assertRaisesRegex(ValueError, "mask_id"):
                    self.load()

    def test_sparse_instance_ids_preserve_observation_order(self):
        mask = np.load(self.sample / "mask.npy")
        mask[mask == 2] = 900000005
        features, _ = compute_cell_morph_features(mask, [9, 900000005, 7], standardize=False)
        np.testing.assert_array_equal(features[:, 0], [9, 4, 6])
        with self.assertRaisesRegex(ValueError, "mask_id"):
            compute_cell_morph_features(mask, [2])

    def test_image_and_coordinates_match(self):
        self.adata.obsm["spatial"][0, 0] = 22
        self.adata.write_h5ad(self.h5ad)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            self.load()
        np.save(self.sample / "HE.npy", np.full((16, 22, 3), 200, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "uint8"):
            self.load()

    def test_no_coordinate_guessing_or_silent_csv_fallback(self):
        self.write_csv()
        del self.adata.obsm["spatial"]
        self.adata.obs["X"] = self.adata.obs["Y"] = 0
        self.adata.write_h5ad(self.h5ad)
        with self.assertRaisesRegex(ValueError, "spatial"):
            self.load()

    def test_unmatched_csv_cell_ids_raise(self):
        self.write_csv()
        (self.sample / "old_meta.csv").write_text("ID,X,Y\n11,3,4\n12,8,7\n13,19,10\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "matching metadata"):
            self.load()
