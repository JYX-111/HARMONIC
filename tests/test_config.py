"""Check that the small example configuration preserves the model settings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from harmonic.config import config_for_export, load_config

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "config_ccc.yaml"


class ConfigTest(unittest.TestCase):
    def load_overrides(self, values):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(yaml.safe_dump(values), encoding="utf-8")
            return load_config(path)

    def test_example_preserves_training_and_scoring(self):
        cfg = load_config(EXAMPLE)
        self.assertEqual(cfg["node_embedding"]["he_patch_um"], 40)
        self.assertEqual(cfg["cmi"]["node_patch_um"], 80)
        self.assertEqual((cfg["cmi"]["local_um"], cfg["cmi"]["global_um"]), (250, 1000))
        self.assertTrue(cfg["cmi"]["exclude_target_cell"])
        self.assertEqual(cfg["train"]["epochs"], 400)
        ssl = cfg["ssl"]
        self.assertEqual((ssl["mask_weight"], ssl["beta_rank"], ssl["gamma_cons"]), (10, 0.1, 10))
        self.assertFalse(ssl["mask_detach_encoder"])
        self.assertEqual(ssl["train_edge_threshold"], 500000)
        self.assertEqual(ssl["cons_edge_threshold"], 300000)
        self.assertEqual(cfg["output"]["keep_top_percent"], 20)
        self.assertFalse(cfg["histology"]["finetune_encoder"])
        self.assertTrue(cfg["node_embedding"]["precompute_he_embedding_if_frozen"])

    def test_single_finetuning_option(self):
        cfg = self.load_overrides({"histology": {"finetune_encoder": True, "local_um": 180}})
        self.assertTrue(cfg["histology"]["finetune_encoder"])
        self.assertFalse(cfg["node_embedding"]["precompute_he_embedding_if_frozen"])
        self.assertNotIn("finetune_he_encoder", cfg["node_embedding"])
        self.assertNotIn("finetune_encoder", cfg["cmi"])
        self.assertNotIn("enabled", cfg["cmi"])
        self.assertEqual(cfg["cmi"]["local_um"], 180)
        self.assertEqual(cfg["node_embedding"]["hf_model_id"], cfg["cmi"]["hf_model_id"])

    def test_relative_paths_and_device(self):
        with patch("torch.cuda.is_available", return_value=False):
            cfg = load_config(EXAMPLE)
        self.assertEqual(cfg["device"], "cpu")
        self.assertEqual(Path(cfg["dataset"]["root"]), EXAMPLE.parents[1] / "data")
        self.assertEqual(Path(cfg["output"]["out_dir"]), EXAMPLE.parents[1] / "outputs")
        self.assertIsNone(cfg["cmi"]["global_he_path"])
        self.assertIsNone(cfg["cmi"]["tile_size_px"])
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(load_config(EXAMPLE)["device"], "cuda")

    def test_export_does_not_embed_local_paths(self):
        cfg = self.load_overrides(
            {"dataset": {"lr_pairs_path": "pairs.csv"}, "cmi": {"global_he_path": "context.npy"}}
        )
        exported = config_for_export(cfg)
        for section, key in (
            ("dataset", "root"),
            ("dataset", "lr_pairs_path"),
            ("output", "out_dir"),
            ("cmi", "global_he_path"),
        ):
            self.assertNotIn(key, exported[section])
            self.assertTrue(Path(cfg[section][key]).is_absolute())
        self.assertEqual(exported["histology"], cfg["histology"])

    def test_overrides_are_isolated(self):
        cfg = self.load_overrides({"device": "cpu", "train": {"epochs": 2}, "model": {"num_heads": 2}})
        self.assertEqual(cfg["train"]["epochs"], 2)
        self.assertEqual(cfg["train"]["lr"], 0.001)
        self.assertEqual(cfg["model"]["num_heads"], 2)
        self.assertEqual(load_config(EXAMPLE)["model"]["num_heads"], 4)

    def test_bad_options_raise(self):
        for value in (
            {"cmi": {"enabled": False}},
            {"histology": {"finetune_encoder": "false"}},
            {"train": {"epoch": 400}},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load_overrides(value)

    def test_sample_directory_names_are_literal(self):
        self.assertEqual(
            self.load_overrides({"dataset": {"sample_id": "2_3"}})["dataset"]["sample_id"], "2_3"
        )
        for value in ("2_3", "001"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "quoted"):
                self.load_overrides({"dataset": {"sample_id": yaml.safe_load(value)}})
