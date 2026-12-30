"""Run the pipeline on a temporary H5AD sample without downloading model weights."""

import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from harmonic import config, models, pipeline


def tiny_encoder(*args, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8)
        model = nn.Sequential(nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(27, 8))
    model.num_features = 8
    return model.eval()


def write_sample(root):
    sample = root / "data" / "section"
    sample.mkdir(parents=True)
    (sample.parent / "lr_pairs.csv").write_text("ligand,receptor\nL1,R1\nL2,R2\n", encoding="utf8")
    rng = np.random.default_rng(9234)
    xy = np.array([(28 + x * 26, 28 + y * 29) for x in range(6) for y in range(5)])
    genes = ["L1", "R1", "L2", "R2"] + [f"G{k}" for k in range(13)]
    cells = [f"barcode-{k}" for k in range(len(xy))]
    ad.AnnData(
        X=rng.poisson(7, size=(len(xy), len(genes))).astype(np.float32),
        obs=pd.DataFrame({"mask_id": np.arange(1, len(xy) + 1)}, index=cells),
        var=pd.DataFrame(index=genes),
        obsm={"spatial": xy},
    ).write_h5ad(sample / "section.h5ad")
    mask = np.zeros((192, 192), dtype=np.int32)
    for label, (x, y) in enumerate(xy, 1):
        mask[y - 2 : y + 3 + label % 4, x - 2 : x + 2 + label % 3] = label
    np.save(sample / "mask.npy", mask)
    np.save(sample / "HE.npy", rng.integers(0, 256, (192, 192, 3), dtype=np.uint8))
    return set(cells)


class PipelineTest(unittest.TestCase):
    def test_empty_graph_stops_before_loading_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_sample(root)
            path = root / "run.yaml"
            settings = {"dataset": {"root": "data", "sample_id": "section", "neighborhood_um": 1}}
            path.write_text(yaml.safe_dump(settings), encoding="utf8")
            with patch.object(pipeline, "load_prov_gigapath_tile_encoder") as load:
                with patch.object(sys, "argv", ["main.py", "--config", str(path)]):
                    with self.assertRaisesRegex(ValueError, "No candidate LR edges"):
                        pipeline.main()
                load.assert_not_called()

    @patch.object(models, "load_prov_gigapath_tile_encoder", tiny_encoder)
    @patch.object(pipeline, "load_prov_gigapath_tile_encoder", tiny_encoder)
    @patch.dict(config._IMAGE_ENCODER, encoder_input_size=12, enc_out_dim=8)
    def test_h5ad_to_ranked_edges(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cells = write_sample(root)
            path = root / "run.yaml"
            for tune in (False, True):
                with self.subTest(finetune=tune):
                    output = "tuned" if tune else "frozen"
                    settings = {
                        "device": "cpu",
                        "dataset": {
                            "root": "data",
                            "sample_id": "section",
                            "mpp": 1,
                            "neighborhood_um": 82,
                            "active_percentile": 40,
                        },
                        "histology": {"local_um": 60, "global_um": 132, "finetune_encoder": tune},
                        "train": {"epochs": 2},
                        "ssl": {"num_mask_edges": 8},
                        "output": {"out_dir": output, "keep_top_percent": 20},
                    }
                    path.write_text(yaml.safe_dump(settings), encoding="utf8")
                    with patch.object(sys, "argv", ["main.py", "--config", str(path)]):
                        pipeline.main()

                    folder = root / output / "section"
                    edges = pd.read_csv(folder / "pred_edges_all.csv")
                    top = pd.read_csv(folder / "pred_edges.csv")
                    self.assertGreater(len(edges), 20)
                    self.assertTrue(edges["sample_id"].eq("section").all())
                    for key in ("src_cell_id", "dst_cell_id"):
                        self.assertTrue(edges[key].isin(cells).all())
                    self.assertEqual(set(zip(edges.ligand, edges.receptor)), {("L1", "R1"), ("L2", "R2")})
                    self.assertTrue(edges.score.between(0, 1).all())
                    self.assertTrue(edges.score.is_monotonic_decreasing)
                    self.assertGreater(edges.score.max(), edges.score.min())
                    self.assertEqual(len(top), math.ceil(len(edges) / 5))
                    np.testing.assert_array_equal(top.score, edges.score.iloc[: len(top)])
