#!/usr/bin/env python3
"""Merge complete parallel A0B activation workers into exact rollout order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cotpressure.capture_parallel import merge_workers
from cotpressure.capture_parallel_config import load_parallel_capture_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/binary_v2_a0b_capture_parallel.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    config = load_parallel_capture_config(parse_args().config.resolve())
    result = merge_workers(config)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
