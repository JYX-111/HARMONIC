"""Score the supplied mouse-brain example with frozen GigaPath and HARMONIC."""
from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from harmonic import pipeline
from harmonic.models import EdgeAwareEncoder, EdgeDecoder, STGeneMLP, global_topk_mask, minmax_01

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "weights" / "harmonic.pt"


def load_checkpoint(data):
    """Check the paired sample and LR table before loading the image encoder."""
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            "Download harmonic.pt from weights_example and place it in weights/ "
            "as described in the README."
        )
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    for filename, expected in checkpoint["input_sha256"].items():
        source = data / filename
        if not source.is_file():
            raise FileNotFoundError(f"Missing {source}. See the mouse brain example in the README.")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input differs from the training example: {source}")
    return checkpoint


def example_config(checkpoint, data, output):
    """Resolve paths on the current machine and keep the training hyperparameters."""
    cfg = deepcopy(checkpoint["cfg"])
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["dataset"]["root"] = str(data.resolve())
    cfg["dataset"]["lr_pairs_path"] = None
    cfg["output"]["out_dir"] = str(output.resolve())
    cfg["cmi"]["global_he_path"] = None
    cfg["cmi"]["cache_enabled"] = False
    return cfg


def load_modules(cfg, checkpoint):
    dims = checkpoint["dimensions"]
    vocab = dims["lr_vocab"]
    n, m, s = cfg["node_embedding"], cfg["model"], cfg["ssl"]
    st = STGeneMLP(dims["gene_dim"], n["st_hidden"], n["st_out_dim"], n["st_num_layers"], n["st_dropout"])
    encoder = EdgeAwareEncoder(
        in_dim=n["enc_out_dim"] + dims["morph_dim"] + n["st_out_dim"],
        hidden_dim=m["hidden_dim"], out_dim=m["out_dim"], num_layers=m["num_layers"],
        heads=m["num_heads"], lr_vocab=vocab, lr_embed_dim=m["lr_embed_dim"],
        edge_mlp_hidden=m["edge_mlp_hidden"], edge_bias_dim=m["edge_bias_dim"],
        dropout=m["dropout"], context_dim=dims["context_dim"],
    )
    decoder = EdgeDecoder(
        node_dim=m["out_dim"], lr_vocab=vocab, lr_embed_dim=s["dec_lr_embed_dim"],
        hidden=s["dec_hidden"], dropout=s["dec_dropout"],
        use_coexpr=s["dec_use_coexpr"], use_cmi=s["dec_use_cmi"],
    )
    modules = torch.nn.ModuleDict({"st_mlp": st, "encoder": encoder, "decoder": decoder})
    modules.load_state_dict(checkpoint["state_dict"], strict=True)
    return modules.eval()


@torch.no_grad()
def predict(cfg, batch, modules, checkpoint):
    dims = checkpoint["dimensions"]
    sample, _, pack, ei, ea, i1, i2, i3, vocab = batch
    if sample["gene_names"] != checkpoint["genes"]:
        raise ValueError("Gene order differs from the checkpoint.")
    if sample["lr_pairs"]["pairs_kept"] != checkpoint["lr_pairs"]:
        raise ValueError("Ligand-receptor mapping differs from the checkpoint.")
    if sample["morph_feature_names"] != dims["morphology"] or vocab != dims["lr_vocab"]:
        raise ValueError("Feature schema differs from the checkpoint.")
    n, m, s = cfg["node_embedding"], cfg["model"], cfg["ssl"]
    st, encoder, decoder = modules["st_mlp"], modules["encoder"], modules["decoder"]
    # The training pipeline batches the ST projection on the selected device
    # and performs final full-graph evaluation on the CPU.
    device = torch.device(cfg["device"])
    st.to(device)
    expression = torch.cat([st(part.to(device)) for part in pack["expr_log_cpu"].split(n["st_batch_size"])])
    x = torch.cat([pack["he_emb_cpu"].float(), pack["morph_feat_cpu"], expression.cpu()], dim=1)
    edge = encoder.compose_edge_attr6(ea, i1, i2, i3)
    states, logits = encoder(
        x, ei, edge, m["dist_sigma"], m["coexpr_log1p"], m["coexpr_scale"],
        m["temperature"], True, context=pack["context_cpu"],
    )
    decoder_logits = pipeline.decoder_forward_chunked(decoder, states, ei, edge, chunk_size=s["dec_chunk_size"])
    strength = logits.mean(dim=1).numpy()
    scores = minmax_01(strength)
    o = cfg["output"]
    keep = global_topk_mask(strength=scores, keep_top_percent=o["keep_top_percent"],
                            min_keep=o["min_keep"], max_keep=o["max_keep"], use_min_keep=o["use_min_keep"])
    return strength, scores, keep, decoder_logits.numpy()


def export(cfg, batch, results, output):
    sample, sid, _, ei, ea = batch[:5]
    strength, scores, keep, _ = results
    output.mkdir(parents=True, exist_ok=True)
    for tag, mask in [("", keep), ("_all", np.ones_like(keep))]:
        pipeline.export_results(cfg, "data", sample, sid, ei, ea, strength, scores, mask, output, tag=tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Directory with example/ and lr_pairs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "predictions",
                        help="New directory for prediction CSVs")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify sample and checkpoint files and load HARMONIC without downloading GigaPath")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.data)
    cfg = example_config(checkpoint, args.data, args.output)
    if args.check_only:
        modules = load_modules(cfg, checkpoint)
        count = sum(p.numel() for p in modules.parameters())
        print(f"Example files verified. Loaded {count:,} HARMONIC parameters.")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    batch = pipeline.build_graph_and_features(cfg, torch.device(cfg["device"]), cfg["proj_device"])
    modules = load_modules(cfg, checkpoint)
    export(cfg, batch, predict(cfg, batch, modules, checkpoint), args.output)


if __name__ == "__main__":
    main()
