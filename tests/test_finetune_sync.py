"""Check that CMI follows the fine-tuned backbone without downloading weights."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from harmonic import losses, models, pipeline


class FinetuneSyncTest(unittest.TestCase):
    def test_live_head_refreshes_targets_after_ten_steps_and_at_inference(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(7)
        backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4))
        backbone.num_features = 4
        initial = [p.detach().clone() for p in backbone.parameters()]
        patches = torch.randint(256, (5, 8, 8, 3), dtype=torch.uint8)
        edges = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 4], [1, 2, 2, 3, 3, 4, 4, 0]])
        attrs = torch.rand(8, 3)
        attrs[:, 2] = 0
        cfg = {
            "node_embedding": {
                "hf_model_id": "tiny",
                "enc_out_dim": 4,
                "encoder_input_size": 8,
                "st_hidden": 8,
                "st_out_dim": 4,
            },
            "histology": {"finetune_encoder": True},
            "cmi": {"enc_out_dim": 4, "z_proj_dim": 2},
            "model": {"hidden_dim": 8, "out_dim": 4, "num_layers": 1, "num_heads": 1},
            "train": {"epochs": 11},
            "ssl": {"num_mask_edges": 0, "dec_hidden": 8},
        }
        pack = {
            "sample": {},
            "N": 5,
            "use_node_embed": True,
            "gene_dim": 3,
            "morph_dim": 1,
            "expr_log_cpu": torch.rand(5, 3),
            "coords_cpu": torch.rand(5, 2),
            "morph_feat_cpu": torch.rand(5, 1),
            "he_patches_u8": patches,
            "context_cpu": (torch.rand(5, 2), torch.rand(5, 2)),
            "global_he_path": "",
        }
        pack["sample"].update(
            edge_index=edges, coords=pack["coords_cpu"], morph_feat_cpu=pack["morph_feat_cpu"]
        )
        refreshes = []

        def refresh(builder, sample, **kwargs):
            # Replace the estimator with a small, deterministic function of the live embeddings.
            image = builder.he_encoder
            self.assertFalse(image.training)
            self.assertFalse(torch.is_grad_enabled())
            z = image(patches)
            terms = z[sample["edge_index"][1], :3].unbind(1)
            refreshes.append((mse.call_count, image, z, losses.build_cmi_target(*terms)))
            return dict(
                cluster_id=torch.arange(5),
                I1=terms[0],
                I2=terms[1],
                I3=terms[2],
                local_context=z[:, :2],
                global_context=z[:, 2:],
            )

        with (
            patch.object(models, "load_prov_gigapath_tile_encoder", return_value=backbone),
            patch.object(
                pipeline, "load_prov_gigapath_tile_encoder", side_effect=AssertionError("Reloaded encoder")
            ),
            patch.object(pipeline.CMIGraphBuilder, "forward", refresh),
            patch.object(pipeline, "_retained_mse", wraps=pipeline._retained_mse) as mse,
            patch.object(pipeline, "build_cmi_target", wraps=losses.build_cmi_target) as targets,
        ):
            trained, _, _ = pipeline.train_and_infer_one_run(
                cfg, 7, pack, edges, attrs, *torch.rand(3, 8), 1, torch.device("cpu")
            )

        image = trained["node_encoder"].he_encoder
        self.assertEqual([r[0] for r in refreshes], [10, 11])
        self.assertEqual(targets.call_count, 3)
        for (_, wrapper, _, expected), call in zip(refreshes, targets.call_args_list[1:]):
            self.assertIs(wrapper, image)
            torch.testing.assert_close(losses.build_cmi_target(*call.args), expected)
        torch.testing.assert_close(mse.call_args.args[4], refreshes[0][3])
        self.assertFalse(torch.equal(refreshes[0][2], refreshes[1][2]))
        self.assertFalse(image.training)
        torch.testing.assert_close(image(patches), refreshes[-1][2])
        self.assertTrue(any(not torch.equal(p, old) for p, old in zip(backbone.parameters(), initial)))
