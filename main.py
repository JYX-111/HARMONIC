"""Train the HARMONIC model on paired spatial transcriptomics and H&E data."""

from pathlib import Path

from harmonic.pipeline import main

if __name__ == "__main__":
    main(default_config=Path(__file__).resolve().parent / "configs" / "config_ccc.yaml")
