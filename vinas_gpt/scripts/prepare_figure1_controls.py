#!/usr/bin/env python3
"""Create natural and nucleotide-scrambled controls for the Figure 1 benchmark."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from generate_figure1_sequences import REALM_KINGDOMS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taxonomy-data", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/figure1/controls"))
    parser.add_argument("--samples-per-realm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def reservoir_sample(
    path: Path, samples_per_realm: int, seed: int
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    rng = random.Random(seed)
    kingdom_to_realm = {
        kingdom: realm
        for realm, kingdoms in REALM_KINGDOMS.items()
        for kingdom in kingdoms
    }
    samples = {realm: [] for realm in REALM_KINGDOMS}
    seen = {realm: 0 for realm in REALM_KINGDOMS}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            if len(row) < 4:
                raise ValueError(f"{path}:{line_number} has fewer than 4 columns")
            realm = kingdom_to_realm.get(row[3].strip())
            if realm is None:
                continue
            sequence = "".join(row[0].split()).upper().replace("T", "U")
            if not sequence:
                continue
            seen[realm] += 1
            record = (row[1].strip(), sequence)
            if len(samples[realm]) < samples_per_realm:
                samples[realm].append(record)
            else:
                replacement = rng.randrange(seen[realm])
                if replacement < samples_per_realm:
                    samples[realm][replacement] = record
    return samples, seen


def shuffle_sequence(sequence: str, rng: random.Random) -> str:
    bases = list(sequence)
    rng.shuffle(bases)
    return "".join(bases)


def main() -> None:
    args = parse_args()
    if args.samples_per_realm <= 0:
        raise ValueError("--samples-per-realm must be positive")
    samples, source_counts = reservoir_sample(
        args.taxonomy_data, args.samples_per_realm, args.seed
    )
    insufficient = {
        realm: count
        for realm, count in source_counts.items()
        if count < args.samples_per_realm
    }
    if insufficient:
        details = ", ".join(
            f"{realm}={count:,}" for realm, count in insufficient.items()
        )
        raise ValueError(
            f"Fewer than {args.samples_per_realm:,} source sequences were "
            f"available for: {details}"
        )

    canonical_samples = {
        realm: [
            record
            for record in records
            if all(base in "AUCG" for base in record[1])
        ]
        for realm, records in samples.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    outputs = {
        "natural_rna": args.output_dir / "natural_rna.fasta",
        "natural_dna": args.output_dir / "natural_dna.fasta",
        "scrambled_rna": args.output_dir / "scrambled_rna.fasta",
        "scrambled_dna": args.output_dir / "scrambled_dna.fasta",
    }
    handles = {name: path.open("w", encoding="ascii", newline="\n") for name, path in outputs.items()}
    try:
        for realm, records in canonical_samples.items():
            for index, (tax_id, rna) in enumerate(records, start=1):
                sample_id = f"{realm}_natural_{index:06d}_taxid_{tax_id}"
                scrambled_id = f"{realm}_scrambled_{index:06d}_taxid_{tax_id}"
                scrambled = shuffle_sequence(rna, rng)
                handles["natural_rna"].write(f">{sample_id}\n{rna}\n")
                handles["natural_dna"].write(f">{sample_id}\n{rna.replace('U', 'T')}\n")
                handles["scrambled_rna"].write(f">{scrambled_id}\n{scrambled}\n")
                handles["scrambled_dna"].write(
                    f">{scrambled_id}\n{scrambled.replace('U', 'T')}\n"
                )
            print(
                f"[{realm}] source={source_counts[realm]:,}; "
                f"sampled={args.samples_per_realm:,}; "
                f"retained_canonical={len(records):,} natural and scrambled controls"
            )
    finally:
        for handle in handles.values():
            handle.close()
    print(f"[READY] Controls written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
