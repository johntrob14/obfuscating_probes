#!/usr/bin/env python3
"""Capture one configured contiguous A0B activation partition."""

from __future__ import annotations

import argparse
from pathlib import Path

from cotpressure.capture_parallel import capture_worker
from cotpressure.capture_parallel_config import (
    load_parallel_capture_config,
    worker_by_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/binary_v2_a0b_capture_parallel.yaml"),
    )
    parser.add_argument("--worker-id", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_parallel_capture_config(args.config.resolve())
    worker = worker_by_id(config, args.worker_id)
    capture_worker(config, worker)
    print(
        f"worker={worker.worker_id} status=complete "
        f"records={worker.record_start}:{worker.record_end}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
