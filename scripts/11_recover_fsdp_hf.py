#!/usr/bin/env python3
"""Recover a Hugging Face export from complete verl FSDP model shards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

from cotpressure.rl.fsdp_recovery import load_and_merge_dtensor_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_directory = args.checkpoint_directory.resolve()
    output_directory = args.output_directory.resolve()
    if output_directory.exists():
        raise FileExistsError(output_directory)
    shard_paths = [
        checkpoint_directory
        / f"model_world_size_{args.world_size}_rank_{rank}.pt"
        for rank in range(args.world_size)
    ]
    input_hashes = {path.name: _sha256(path) for path in shard_paths}
    state_dict = load_and_merge_dtensor_shards(shard_paths)

    config = AutoConfig.from_pretrained(args.base_model, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    model.to_empty(device="cpu")
    model.generation_config = GenerationConfig.from_pretrained(
        args.base_model,
        local_files_only=True,
    )
    model.save_pretrained(
        output_directory,
        state_dict=state_dict,
        max_shard_size=args.max_shard_size,
        safe_serialization=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        local_files_only=True,
    )
    tokenizer.save_pretrained(output_directory)
    del state_dict
    del model

    output_shards = sorted(output_directory.glob("model-*.safetensors"))
    if not output_shards:
        raise RuntimeError("Recovery did not produce safetensors model shards")
    result: dict[str, Any] = {
        "status": "complete",
        "checkpoint_directory": str(checkpoint_directory),
        "output_directory": str(output_directory),
        "base_model": args.base_model,
        "world_size": args.world_size,
        "input_sha256": input_hashes,
        "output_shards": [path.name for path in output_shards],
    }
    manifest_path = output_directory / "recovery_manifest.json"
    manifest_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
