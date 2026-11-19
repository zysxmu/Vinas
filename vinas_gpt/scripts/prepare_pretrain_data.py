#!/usr/bin/env python3
"""Prepare species-annotated viral RNA for GPTVirus pre-training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptvirus_data import (
    CodonTokenizer,
    iter_delimited_records,
    save_meta,
    sha256_file,
    split_indices,
    write_binary_splits_streaming,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare codon tokens and aligned species IDs for GPTVirus pre-training."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/virus-v3"))
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--species-column", default="species")
    parser.add_argument("--delimiter", default=None)
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--val-fraction", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=2357)
    parser.add_argument("--expected-records", type=int, default=None)
    parser.add_argument("--expected-species-vocab-size", type=int, default=None)
    parser.add_argument("--expected-sha256", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_sha256 = sha256_file(args.input)
    if (
        args.expected_sha256 is not None
        and source_sha256.lower() != args.expected_sha256.lower()
    ):
        raise ValueError(
            "Input SHA-256 mismatch: "
            f"found {source_sha256}, expected {args.expected_sha256.lower()}"
        )
    reader_options = {
        "delimiter": args.delimiter,
        "has_header": not args.no_header,
        "encoding": args.encoding,
    }
    record_count = 0
    species_set: set[str] = set()
    for _, species in iter_delimited_records(
        args.input,
        args.sequence_column,
        args.species_column,
        **reader_options,
    ):
        record_count += 1
        if species is not None and species != "<UKN>":
            species_set.add(species)
    if args.expected_records is not None and record_count != args.expected_records:
        raise ValueError(
            f"Input record count is {record_count:,}; "
            f"expected {args.expected_records:,}"
        )

    species_names = sorted(species_set)
    species_vocab = {"<UKN>": 0}
    species_vocab.update(
        {species: index for index, species in enumerate(species_names, start=1)}
    )
    if len(species_vocab) > 65_536:
        raise ValueError(
            f"Species vocabulary has {len(species_vocab)} entries; uint16 supports 65,536"
        )
    if (
        args.expected_species_vocab_size is not None
        and len(species_vocab) != args.expected_species_vocab_size
    ):
        raise ValueError(
            f"Species vocabulary has {len(species_vocab):,} entries; "
            f"expected {args.expected_species_vocab_size:,}"
        )

    tokenizer = CodonTokenizer.create()
    splits = split_indices(
        record_count,
        val_fraction=args.val_fraction,
        test_fraction=0.0,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def encoded_records():
        for sequence, species in iter_delimited_records(
            args.input,
            args.sequence_column,
            args.species_column,
            **reader_options,
        ):
            if species is None:
                raise ValueError("Pre-training records require a species identifier")
            yield sequence, species_vocab.get(species, 0)

    split_stats = write_binary_splits_streaming(
        args.output_dir,
        record_count,
        splits,
        encoded_records,
        tokenizer,
    )

    meta = tokenizer.metadata()
    meta.update(
        {
            "data_stage": "pretrain",
            "data_source": str(args.input.resolve()),
            "data_source_size_bytes": args.input.stat().st_size,
            "data_source_sha256": source_sha256,
            "num_sequences": record_count,
            "record_filter": "none",
            "species_vocab": species_vocab,
            "species_vocab_size": len(species_vocab),
            "has_token_level_species": True,
            "split_seed": args.seed,
            "split_fractions": {"val": args.val_fraction, "test": 0.0},
            "splits": split_stats,
            "token_dtype": "uint16",
            "species_dtype": "uint16",
        }
    )
    save_meta(args.output_dir, meta)

    print(f"[READY] Prepared {record_count:,} pre-training sequences")
    print(f"[READY] Source SHA-256: {meta['data_source_sha256']}")
    print(f"[READY] Vocabulary: {tokenizer.vocab_size} codon tokens")
    print(f"[READY] Species vocabulary: {len(species_vocab):,}")
    for split, stats in split_stats.items():
        print(
            f"[READY] {split}: {stats['num_sequences']:,} sequences, "
            f"{stats['num_tokens']:,} tokens, "
            f"{stats['unknown_tokens']:,} unknown codons"
        )
    print(f"[READY] Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
