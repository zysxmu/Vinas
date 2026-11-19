#!/usr/bin/env python3
"""Validate GPTVirus data, hardware, and checkpoint contracts before training."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np


REQUIRED_DATA_FILES = (
    "train.bin",
    "val.bin",
    "species_token_train.bin",
    "species_token_val.bin",
    "meta.pkl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate GPTVirus training inputs.")
    parser.add_argument("stage", choices=("pretrain", "sft", "checkpoint"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default="virus-v3")
    parser.add_argument("--checkpoint", default="model_ckpt/pretrain/ckpt.pt")
    parser.add_argument("--expected-gpus", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument(
        "--skip-gpu",
        action="store_true",
        help="Validate files without requiring CUDA. Training launchers do not use this.",
    )
    return parser.parse_args()


def load_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in the active environment.") from exc
    return torch


def check_gpus(torch, expected_gpus: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    count = torch.cuda.device_count()
    if count < expected_gpus:
        raise RuntimeError(f"Found {count} CUDA GPU(s), expected at least {expected_gpus}.")
    names = [torch.cuda.get_device_name(index) for index in range(count)]
    print(f"[OK] CUDA GPUs: {count} ({'; '.join(names)})")


def stream_extrema(array: np.memmap) -> tuple[int, int]:
    minimum = None
    maximum = None
    chunk_size = 1_000_000
    for start in range(0, len(array), chunk_size):
        chunk = np.asarray(array[start : start + chunk_size])
        chunk_min = int(chunk.min())
        chunk_max = int(chunk.max())
        minimum = chunk_min if minimum is None else min(minimum, chunk_min)
        maximum = chunk_max if maximum is None else max(maximum, chunk_max)
    if minimum is None or maximum is None:
        raise RuntimeError("Encountered an empty binary stream")
    return minimum, maximum


def stream_is_constant(array: np.memmap, expected: int) -> bool:
    chunk_size = 1_000_000
    return all(
        bool(np.all(array[start : start + chunk_size] == expected))
        for start in range(0, len(array), chunk_size)
    )


def check_dataset(
    data_root: Path,
    dataset: str,
    *,
    expected_stage: str | None = None,
    block_size: int | None = None,
) -> tuple[dict, dict[str, dict[str, int]]]:
    data_dir = data_root / dataset
    missing = [
        str(data_dir / name)
        for name in REQUIRED_DATA_FILES
        if not (data_dir / name).is_file()
    ]
    if missing:
        raise RuntimeError("Missing prepared dataset files:\n  " + "\n  ".join(missing))

    with (data_dir / "meta.pkl").open("rb") as handle:
        meta = pickle.load(handle)
    for key in ("vocab_size", "species_vocab_size"):
        if key not in meta:
            raise RuntimeError(f"{data_dir / 'meta.pkl'} is missing key: {key}")
    if expected_stage and meta.get("data_stage") not in (None, expected_stage):
        raise RuntimeError(
            f"Dataset stage mismatch: meta data_stage={meta.get('data_stage')!r}, "
            f"expected {expected_stage!r}"
        )

    token_dtype = np.dtype(meta.get("token_dtype", "uint16"))
    species_dtype = np.dtype(meta.get("species_dtype", "uint16"))
    split_stats: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        tokens = np.memmap(data_dir / f"{split}.bin", dtype=token_dtype, mode="r")
        species = np.memmap(
            data_dir / f"species_token_{split}.bin",
            dtype=species_dtype,
            mode="r",
        )
        if len(tokens) != len(species):
            raise RuntimeError(
                f"{dataset}/{split}: token/species length mismatch "
                f"({len(tokens)} != {len(species)})"
            )
        if not len(tokens):
            raise RuntimeError(f"{dataset}/{split}: empty token stream")
        if block_size is not None and len(tokens) <= block_size:
            raise RuntimeError(
                f"{dataset}/{split}: {len(tokens)} tokens are insufficient for "
                f"block_size={block_size}"
            )

        token_min, token_max = stream_extrema(tokens)
        species_min, species_max = stream_extrema(species)
        if token_min < 0 or token_max >= int(meta["vocab_size"]):
            raise RuntimeError(
                f"{dataset}/{split}: token IDs [{token_min}, {token_max}] exceed "
                f"vocab_size={meta['vocab_size']}"
            )
        if species_min < 0 or species_max >= int(meta["species_vocab_size"]):
            raise RuntimeError(
                f"{dataset}/{split}: species IDs [{species_min}, {species_max}] exceed "
                f"species_vocab_size={meta['species_vocab_size']}"
            )
        split_stats[split] = {
            "tokens": len(tokens),
            "token_min": token_min,
            "token_max": token_max,
            "species_min": species_min,
            "species_max": species_max,
        }

    print(
        f"[OK] Dataset {dataset}: vocab_size={meta['vocab_size']}, "
        f"species_vocab_size={meta['species_vocab_size']}, streams={split_stats}"
    )
    return meta, split_stats


def clean_state_dict(state: dict) -> dict:
    cleaned = {}
    for original_name, tensor in state.items():
        name = original_name
        for prefix in ("module.", "_orig_mod."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        cleaned[name] = tensor
    return cleaned


def load_checkpoint(torch, path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def check_checkpoint(
    torch,
    checkpoint_path: str,
    *,
    require_medium: bool = True,
) -> tuple[dict, int | None]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise RuntimeError(f"Checkpoint not found: {path}")
    checkpoint = load_checkpoint(torch, path)
    required = ("model", "model_args", "iter_num", "best_val_loss")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise RuntimeError(f"Checkpoint is missing keys: {', '.join(missing)}")

    args = checkpoint["model_args"]
    expected = {"n_layer": 24, "n_head": 16, "n_embd": 1024, "block_size": 512}
    if require_medium:
        mismatch = {
            key: (args.get(key), value)
            for key, value in expected.items()
            if args.get(key) != value
        }
        if mismatch:
            details = ", ".join(
                f"{key}={actual!r} (expected {wanted})"
                for key, (actual, wanted) in mismatch.items()
            )
            raise RuntimeError(f"Checkpoint architecture mismatch: {details}")

    state = clean_state_dict(checkpoint["model"])
    species = state.get("species_embedding.weight")
    species_rows = int(species.shape[0]) if species is not None else None
    if species_rows is None:
        raise RuntimeError("Checkpoint does not contain species_embedding.weight")
    if args.get("species_vocab_size", species_rows) != species_rows:
        raise RuntimeError(
            "Checkpoint species metadata does not match the embedding tensor: "
            f"model_args={args.get('species_vocab_size')}, tensor_rows={species_rows}"
        )

    print(
        f"[OK] Checkpoint {path}: iter={checkpoint['iter_num']}, "
        f"best_val_loss={checkpoint['best_val_loss']}, model_args={args}, "
        f"species_embeddings={species_rows}"
    )
    return args, species_rows


def check_sft_contract(
    data_root: Path,
    dataset: str,
    meta: dict,
    checkpoint_args: dict,
    species_rows: int,
) -> None:
    expected_species_size = species_rows + 1
    if int(meta["species_vocab_size"]) != expected_species_size:
        raise RuntimeError(
            "SFT metadata must reserve exactly one new species index: "
            f"meta species_vocab_size={meta['species_vocab_size']}, "
            f"expected={expected_species_size}"
        )
    if int(meta.get("special_species_id", -1)) != species_rows:
        raise RuntimeError(
            "SFT special_species_id must equal the number of pre-trained species: "
            f"special_species_id={meta.get('special_species_id')}, expected={species_rows}"
        )
    if int(meta["vocab_size"]) != int(checkpoint_args["vocab_size"]):
        raise RuntimeError(
            "SFT codon vocabulary does not match the pre-training checkpoint: "
            f"dataset={meta['vocab_size']}, checkpoint={checkpoint_args['vocab_size']}"
        )

    data_dir = data_root / dataset
    species_dtype = np.dtype(meta.get("species_dtype", "uint16"))
    for split in ("train", "val"):
        species = np.memmap(
            data_dir / f"species_token_{split}.bin",
            dtype=species_dtype,
            mode="r",
        )
        if not stream_is_constant(species, species_rows):
            minimum, maximum = stream_extrema(species)
            raise RuntimeError(
                f"{dataset}/{split}: all unannotated SFT species IDs must be "
                f"{species_rows}, observed range [{minimum}, {maximum}]"
            )
    print(
        f"[OK] SFT contract: shared species index={species_rows}, "
        "initialized from the mean pre-trained species embedding"
    )


def main() -> None:
    args = parse_args()
    if args.expected_gpus < 1:
        raise RuntimeError("--expected-gpus must be positive")
    if args.grad_accum is not None and args.grad_accum % args.expected_gpus != 0:
        raise RuntimeError(
            "gradient_accumulation_steps must be divisible by the DDP world size: "
            f"{args.grad_accum} % {args.expected_gpus} != 0"
        )

    torch = None
    if args.stage in ("sft", "checkpoint") or not args.skip_gpu:
        torch = load_torch()
    if not args.skip_gpu:
        check_gpus(torch, args.expected_gpus)

    if args.stage == "pretrain":
        check_dataset(
            args.data_root,
            args.dataset,
            expected_stage="pretrain",
            block_size=args.block_size,
        )
    elif args.stage == "sft":
        meta, _ = check_dataset(
            args.data_root,
            args.dataset,
            expected_stage="sft",
            block_size=args.block_size,
        )
        checkpoint_args, species_rows = check_checkpoint(torch, args.checkpoint)
        check_sft_contract(
            args.data_root,
            args.dataset,
            meta,
            checkpoint_args,
            species_rows,
        )
    else:
        check_checkpoint(torch, args.checkpoint)

    print("[READY] GPTVirus inputs passed all requested checks.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
