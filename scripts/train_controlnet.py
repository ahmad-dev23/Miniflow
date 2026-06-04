"""
ControlNet training entry point.

Usage:
    python scripts/train_controlnet.py
    python scripts/train_controlnet.py training.train_batch_size=2
    python scripts/train_controlnet.py --config-path ../configs --config-name train_controlnet
"""

import sys
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omegaconf import OmegaConf

from miniflow.models.controlnet_wrapper import ControlNetTrainer


def main() -> None:
    config_path = Path(__file__).resolve().parent.parent / "configs" / "train_controlnet.yaml"
    config      = OmegaConf.load(config_path)

    # Allow CLI overrides: e.g. training.learning_rate=5e-6
    if len(sys.argv) > 1:
        overrides = OmegaConf.from_dotlist(sys.argv[1:])
        config    = OmegaConf.merge(config, overrides)

    print(OmegaConf.to_yaml(config))

    trainer = ControlNetTrainer(config)
    # KeyboardInterrupt (Ctrl+C) is caught inside trainer.train() and saves
    # a checkpoint before exiting — no need to wrap it here as well.
    trainer.train()


if __name__ == "__main__":
    main()
