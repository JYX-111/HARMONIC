"""Train HARMONIC using configs/config_ccc.yaml or a file supplied with --config."""

from pathlib import Path

from harmonic.pipeline import main

if __name__ == "__main__":
    main(default_config=Path(__file__).resolve().parent / "configs" / "config_ccc.yaml")
