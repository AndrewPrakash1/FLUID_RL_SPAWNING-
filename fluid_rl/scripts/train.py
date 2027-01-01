"""Fixed training entry point: python -m fluid_rl.scripts.train --config <yaml>."""

from __future__ import annotations

import argparse

from ..config import load_config
from ..training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Fluid RL training")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
