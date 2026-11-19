"""Shared data preparation utilities for GPTVirus pre-training and SFT."""

from __future__ import annotations

import csv
import hashlib
import os
import pickle
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np


SPECIAL_TOKEN_NAMES = ("<SOS>", "<EOS>", "<PAD>", "<UKN>", "<MSK>")


@dataclass(frozen=True)
class CodonTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]
    sos_token: int
    eos_token: int
    pad_token: int
    ukn_token: int
    msk_token: int

    @classmethod
    def create(cls) -> "CodonTokenizer":
        codons = ["".join(parts) for parts in product(("A", "U", "C", "G"), repeat=3)]
        tokens = codons + list(SPECIAL_TOKEN_NAMES)
        stoi = {token: index for index, token in enumerate(tokens)}
        return cls(
            stoi=stoi,
            itos={index: token for token, index in stoi.items()},
            sos_token=stoi["<SOS>"],
            eos_token=stoi["<EOS>"],
            pad_token=stoi["<PAD>"],
            ukn_token=stoi["<UKN>"],
            msk_token=stoi["<MSK>"],
        )

    @classmethod
    def from_meta(cls, meta: dict) -> "CodonTokenizer":
        required = ("stoi", "itos", "special_tokens", "vocab_size")
        missing = [key for key in required if key not in meta]
        if missing:
            raise ValueError(f"Pre-training metadata is missing: {', '.join(missing)}")

        special = meta["special_tokens"]
        required_special = ("sos", "eos", "pad", "ukn", "msk")
        missing_special = [key for key in required_special if key not in special]
        if missing_special:
            raise ValueError(
                "Pre-training metadata is missing special token IDs: "
                + ", ".join(missing_special)
            )

        stoi = {str(key): int(value) for key, value in meta["stoi"].items()}
        itos = {int(key): str(value) for key, value in meta["itos"].items()}
        tokenizer = cls(
            stoi=stoi,
            itos=itos,
            sos_token=int(special["sos"]),
            eos_token=int(special["eos"]),
            pad_token=int(special["pad"]),
            ukn_token=int(special["ukn"]),
            msk_token=int(special["msk"]),
        )
        if tokenizer.vocab_size != int(meta["vocab_size"]):
            raise ValueError(
                "Tokenizer size does not match pre-training metadata: "
                f"{tokenizer.vocab_size} != {meta['vocab_size']}"
            )
        return tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, sequence: str) -> list[int]:
        normalized = "".join(sequence.split()).upper().replace("T", "U")
        if not normalized:
            raise ValueError("Encountered an empty sequence")

        codons = [normalized[index : index + 3] for index in range(0, len(normalized), 3)]
        ids = [
            self.stoi.get(codon, self.ukn_token) if len(codon) == 3 else self.ukn_token
            for codon in codons
        ]
        return [self.sos_token, *ids, self.eos_token]

    def metadata(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "vocab_type": "codon",
            "stoi": self.stoi,
            "itos": self.itos,
            "special_tokens": {
                "sos": self.sos_token,
                "eos": self.eos_token,
                "pad": self.pad_token,
                "ukn": self.ukn_token,
                "msk": self.msk_token,
            },
            "tokenizer_config": {
                "add_special_tokens": True,
                "normalize_dna_to_rna": True,
                "incomplete_codon": "ukn",
            },
        }


def parse_delimiter(value: str | None, path: Path) -> str:
    if value is None:
        return "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    if value == r"\t":
        return "\t"
    if len(value) != 1:
        raise ValueError("Delimiter must be one character or the literal \\t")
    return value


def resolve_column(column: str, header: Sequence[str] | None, label: str) -> int:
    try:
        return int(column)
    except ValueError:
        if header is None:
            raise ValueError(
                f"{label} column {column!r} is a name, but --no-header was supplied"
            )
        normalized = {name.strip(): index for index, name in enumerate(header)}
        if column not in normalized:
            available = ", ".join(repr(name) for name in header)
            raise ValueError(
                f"{label} column {column!r} was not found. Available columns: {available}"
            )
        return normalized[column]


def iter_delimited_records(
    input_path: Path,
    sequence_column: str,
    species_column: str | None = None,
    *,
    delimiter: str | None = None,
    has_header: bool = True,
    encoding: str = "utf-8",
) -> Iterator[tuple[str, str | None]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input data file not found: {input_path}")

    actual_delimiter = parse_delimiter(delimiter, input_path)
    record_count = 0
    with input_path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=actual_delimiter)
        header = next(reader, None) if has_header else None
        if has_header and header is None:
            raise ValueError(f"Input data file is empty: {input_path}")

        sequence_index = resolve_column(sequence_column, header, "Sequence")
        species_index = (
            resolve_column(species_column, header, "Species")
            if species_column is not None
            else None
        )
        first_data_line = 2 if has_header else 1
        for line_number, row in enumerate(reader, start=first_data_line):
            if not row or all(not value.strip() for value in row):
                continue
            required_index = max(
                sequence_index,
                species_index if species_index is not None else sequence_index,
            )
            if required_index >= len(row):
                raise ValueError(
                    f"Line {line_number} has {len(row)} columns; "
                    f"column index {required_index} is required"
                )
            sequence = row[sequence_index].strip()
            species = row[species_index].strip() if species_index is not None else None
            if not sequence:
                raise ValueError(f"Line {line_number} has an empty sequence")
            if species_index is not None and not species:
                raise ValueError(f"Line {line_number} has an empty species identifier")
            record_count += 1
            yield sequence, species

    if not record_count:
        raise ValueError(f"No usable records were read from {input_path}")


def read_delimited_records(
    input_path: Path,
    sequence_column: str,
    species_column: str | None = None,
    *,
    delimiter: str | None = None,
    has_header: bool = True,
    encoding: str = "utf-8",
) -> list[tuple[str, str | None]]:
    """Read a small delimited dataset into memory.

    Large training datasets should use ``iter_delimited_records`` and
    ``write_binary_splits_streaming`` instead.
    """
    return list(
        iter_delimited_records(
            input_path,
            sequence_column,
            species_column,
            delimiter=delimiter,
            has_header=has_header,
            encoding=encoding,
        )
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def split_indices(
    count: int,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, np.ndarray]:
    if count < 2:
        raise ValueError("At least two sequences are required")
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Split fractions must be non-negative and sum to less than one")

    def split_count(fraction: float) -> int:
        return max(1, int(round(count * fraction))) if fraction > 0 else 0

    val_count = split_count(val_fraction)
    test_count = split_count(test_fraction)
    while val_count + test_count >= count:
        if test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1
        else:
            break

    indices = np.random.default_rng(seed).permutation(count)
    test_end = test_count
    val_end = test_end + val_count
    result = {
        "train": indices[val_end:],
        "val": indices[test_end:val_end],
    }
    if test_count:
        result["test"] = indices[:test_end]
    return result


def write_binary_split(
    output_dir: Path,
    split: str,
    records: Sequence[tuple[str, int]],
    indices: Iterable[int],
    tokenizer: CodonTokenizer,
) -> dict[str, int]:
    selected = [int(index) for index in indices]
    if not selected:
        raise ValueError(f"The {split} split is empty")

    token_count = sum(len(tokenizer.encode(records[index][0])) for index in selected)
    token_path = output_dir / f"{split}.bin"
    species_path = output_dir / f"species_token_{split}.bin"
    token_array = np.memmap(token_path, dtype=np.uint16, mode="w+", shape=(token_count,))
    species_array = np.memmap(
        species_path, dtype=np.uint16, mode="w+", shape=(token_count,)
    )

    cursor = 0
    unknown_count = 0
    for index in selected:
        sequence, species_id = records[index]
        if not 0 <= species_id <= np.iinfo(np.uint16).max:
            raise ValueError(
                f"Species ID {species_id} cannot be represented as uint16"
            )
        token_ids = np.asarray(tokenizer.encode(sequence), dtype=np.uint16)
        end = cursor + len(token_ids)
        token_array[cursor:end] = token_ids
        species_array[cursor:end] = np.uint16(species_id)
        unknown_count += int(np.count_nonzero(token_ids == tokenizer.ukn_token))
        cursor = end

    token_array.flush()
    species_array.flush()
    return {
        "num_sequences": len(selected),
        "num_tokens": token_count,
        "unknown_tokens": unknown_count,
    }


def write_binary_splits_streaming(
    output_dir: Path,
    record_count: int,
    splits: dict[str, Iterable[int]],
    records_factory: Callable[[], Iterable[tuple[str, int]]],
    tokenizer: CodonTokenizer,
    *,
    flush_tokens: int = 1_000_000,
) -> dict[str, dict[str, int]]:
    """Write aligned token/species streams without retaining sequences in memory."""
    if record_count < 1:
        raise ValueError("At least one record is required")
    if flush_tokens < 1:
        raise ValueError("flush_tokens must be positive")

    split_names = tuple(splits)
    if not split_names:
        raise ValueError("At least one split is required")
    if len(split_names) > np.iinfo(np.uint8).max:
        raise ValueError("Too many splits for the streaming lookup")

    unassigned = np.iinfo(np.uint8).max
    split_lookup = np.full(record_count, unassigned, dtype=np.uint8)
    for split_id, split_name in enumerate(split_names):
        indices = np.asarray(list(splits[split_name]), dtype=np.int64)
        if not len(indices):
            raise ValueError(f"The {split_name} split is empty")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"The {split_name} split contains duplicate indices")
        if int(indices.min()) < 0 or int(indices.max()) >= record_count:
            raise ValueError(f"The {split_name} split contains an invalid record index")
        if np.any(split_lookup[indices] != unassigned):
            raise ValueError(f"The {split_name} split overlaps another split")
        split_lookup[indices] = split_id
    if np.any(split_lookup == unassigned):
        raise ValueError("The supplied splits do not cover every input record")

    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        name: {"num_sequences": 0, "num_tokens": 0, "unknown_tokens": 0}
        for name in split_names
    }
    token_chunks: dict[str, list[np.ndarray]] = {name: [] for name in split_names}
    species_chunks: dict[str, list[np.ndarray]] = {name: [] for name in split_names}
    buffered_tokens = {name: 0 for name in split_names}
    temporary_paths: list[Path] = []
    final_paths: list[Path] = []
    handles: dict[tuple[str, str], object] = {}
    write_completed = False

    def flush(split_name: str) -> None:
        if not token_chunks[split_name]:
            return
        np.concatenate(token_chunks[split_name]).tofile(
            handles[(split_name, "tokens")]
        )
        np.concatenate(species_chunks[split_name]).tofile(
            handles[(split_name, "species")]
        )
        token_chunks[split_name].clear()
        species_chunks[split_name].clear()
        buffered_tokens[split_name] = 0

    try:
        for split_name in split_names:
            token_path = output_dir / f"{split_name}.bin"
            species_path = output_dir / f"species_token_{split_name}.bin"
            for kind, final_path in (
                ("tokens", token_path),
                ("species", species_path),
            ):
                temporary_path = final_path.with_name(final_path.name + ".tmp")
                temporary_paths.append(temporary_path)
                final_paths.append(final_path)
                handles[(split_name, kind)] = temporary_path.open("wb")

        observed_count = 0
        for index, (sequence, species_id) in enumerate(records_factory()):
            if index >= record_count:
                raise ValueError(
                    "The record source changed between passes: "
                    f"expected {record_count} records, found more"
                )
            if not 0 <= species_id <= np.iinfo(np.uint16).max:
                raise ValueError(
                    f"Species ID {species_id} cannot be represented as uint16"
                )

            split_name = split_names[int(split_lookup[index])]
            token_ids = np.asarray(tokenizer.encode(sequence), dtype=np.uint16)
            species_ids = np.full(len(token_ids), species_id, dtype=np.uint16)
            token_chunks[split_name].append(token_ids)
            species_chunks[split_name].append(species_ids)
            buffered_tokens[split_name] += len(token_ids)

            split_stats = stats[split_name]
            split_stats["num_sequences"] += 1
            split_stats["num_tokens"] += len(token_ids)
            split_stats["unknown_tokens"] += int(
                np.count_nonzero(token_ids == tokenizer.ukn_token)
            )
            observed_count += 1

            if buffered_tokens[split_name] >= flush_tokens:
                flush(split_name)

        if observed_count != record_count:
            raise ValueError(
                "The record source changed between passes: "
                f"expected {record_count} records, found {observed_count}"
            )
        for split_name in split_names:
            flush(split_name)
        write_completed = True
    finally:
        for handle in handles.values():
            handle.close()
        if not write_completed:
            for temporary_path in temporary_paths:
                temporary_path.unlink(missing_ok=True)

    try:
        for temporary_path, final_path in zip(temporary_paths, final_paths):
            os.replace(temporary_path, final_path)
    except Exception:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
        raise

    return stats


def save_meta(output_dir: Path, meta: dict) -> None:
    with (output_dir / "meta.pkl").open("wb") as handle:
        pickle.dump(meta, handle)


def load_meta(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)
