#!/usr/bin/env python3
"""Prepare one unannotated sequence dataset for GPTVirus SFT."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptvirus_data import (
    CodonTokenizer,
    iter_delimited_records,
    load_meta,
    save_meta,
    sha256_file,
    split_indices,
    write_binary_splits_streaming,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare one GPTVirus SFT branch. Run this command independently for "
            "each of the three fine-tuning datasets."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--pretrain-meta", type=Path, default=Path("data/virus-v3/meta.pkl")
    )
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--delimiter", default=None)
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2357)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_sha256 = sha256_file(args.input)
    pretrain_meta = load_meta(args.pretrain_meta)
    tokenizer = CodonTokenizer.from_meta(pretrain_meta)
    if "species_vocab_size" not in pretrain_meta:
        raise ValueError("Pre-training metadata does not contain species_vocab_size")

    pretrain_species_count = int(pretrain_meta["species_vocab_size"])
    special_species_id = pretrain_species_count
    species_vocab_size = pretrain_species_count + 1
    if species_vocab_size > 65_536:
        raise ValueError(
            f"SFT species vocabulary has {species_vocab_size} entries; "
            "uint16 supports 65,536"
        )
    reader_options = {
        "delimiter": args.delimiter,
        "has_header": not args.no_header,
        "encoding": args.encoding,
    }
    record_count = sum(
        1
        for _ in iter_delimited_records(
            args.input,
            args.sequence_column,
            **reader_options,
        )
    )
    splits = split_indices(
        record_count,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    output_dir = args.output_root / args.dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    def encoded_records():
        for sequence, _ in iter_delimited_records(
            args.input,
            args.sequence_column,
            **reader_options,
        ):
            yield sequence, special_species_id

    split_stats = write_binary_splits_streaming(
        output_dir,
        record_count,
        splits,
        encoded_records,
        tokenizer,
    )

    meta = tokenizer.metadata()
    meta.update(
        {
            "data_stage": "sft",
            "dataset_name": args.dataset_name,
            "data_source": str(args.input.resolve()),
            "data_source_size_bytes": args.input.stat().st_size,
            "data_source_sha256": source_sha256,
            "num_sequences": record_count,
            "pretrain_meta": str(args.pretrain_meta.resolve()),
            "pretrain_species_vocab_size": pretrain_species_count,
            "species_vocab_size": species_vocab_size,
            "special_species_id": special_species_id,
            "species_condition": "unannotated_shared",
            "species_initialization": "mean_of_pretrained_species_embeddings",
            "has_token_level_species": True,
            "split_seed": args.seed,
            "split_fractions": {
                "val": args.val_fraction,
                "test": args.test_fraction,
            },
            "splits": split_stats,
            "token_dtype": "uint16",
            "species_dtype": "uint16",
        }
    )
    save_meta(output_dir, meta)

    print(f"[READY] Prepared SFT dataset: {args.dataset_name}")
    print(f"[READY] Source SHA-256: {meta['data_source_sha256']}")
    print(f"[READY] Shared unannotated species index: {special_species_id}")
    print(f"[READY] SFT species vocabulary size: {species_vocab_size}")
    for split, stats in split_stats.items():
        print(
            f"[READY] {split}: {stats['num_sequences']:,} sequences, "
            f"{stats['num_tokens']:,} tokens, "
            f"{stats['unknown_tokens']:,} unknown codons"
        )
    print(f"[READY] Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
