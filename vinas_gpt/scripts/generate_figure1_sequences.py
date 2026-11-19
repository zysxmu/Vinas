#!/usr/bin/env python3
"""Generate realm-stratified viral RNA sequences from a GPTVirus checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


REALM_KINGDOMS = {
    "Duplodnaviria": {"Heunggongvirae"},
    "Monodnaviria": {"Loebvirae", "Sangervirae", "Shotokuvirae", "Trapavirae"},
    "Riboviria": {"Orthornavirae", "Pararnavirae"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GPTVirus sequences grouped by the three viral realms used in "
            "Figure 1 of King et al. The model is conditioned on sampled species IDs "
            "because GPTVirus was not trained with textual realm prompts."
        )
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--meta", required=True, type=Path)
    parser.add_argument(
        "--taxonomy-data",
        required=True,
        type=Path,
        help=(
            "Headerless CSV used for pre-training. Expected columns are sequence, "
            "taxonomy ID, Viruses, ICTV kingdom, phylum, class, order, family, genus, "
            "species, and virus name."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/figure1/generated"))
    parser.add_argument("--samples-per-realm", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-codons", type=int, default=1023)
    parser.add_argument("--min-new-codons", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse atomically saved batches in the output directory.",
    )
    return parser.parse_args()


def load_metadata(path: Path) -> dict:
    with path.open("rb") as handle:
        meta = pickle.load(handle)
    required = {"itos", "special_tokens", "species_vocab", "species_vocab_size"}
    missing = sorted(required.difference(meta))
    if missing:
        raise ValueError(f"Metadata is missing required fields: {', '.join(missing)}")
    return meta


def realm_species_counts(taxonomy_data: Path, species_vocab: dict[str, int]) -> dict[str, Counter]:
    kingdom_to_realm = {
        kingdom: realm
        for realm, kingdoms in REALM_KINGDOMS.items()
        for kingdom in kingdoms
    }
    counts = {realm: Counter() for realm in REALM_KINGDOMS}
    with taxonomy_data.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            if len(row) < 4:
                raise ValueError(
                    f"{taxonomy_data}:{line_number} has {len(row)} columns; at least 4 are required"
                )
            tax_id = row[1].strip()
            realm = kingdom_to_realm.get(row[3].strip())
            model_species_id = species_vocab.get(tax_id)
            if realm is not None and model_species_id is not None:
                counts[realm][int(model_species_id)] += 1

    empty = [realm for realm, values in counts.items() if not values]
    if empty:
        raise ValueError(
            "No model species IDs were found for these realms: " + ", ".join(empty)
        )
    return counts


def clean_state_dict(state_dict: dict) -> dict:
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        cleaned[key] = value
    return cleaned


def decode_codons(token_ids: list[int], itos: dict, special_ids: set[int]) -> str:
    codons = []
    for token_id in token_ids:
        if token_id in special_ids:
            continue
        token = str(itos[int(token_id)]).upper().replace("T", "U")
        if len(token) != 3 or any(base not in "AUCG" for base in token):
            raise ValueError(f"Token {token_id} does not decode to a canonical RNA codon: {token!r}")
        codons.append(token)
    return "".join(codons)


def realm_seed(seed: int, realm: str) -> int:
    digest = hashlib.sha256(f"{seed}:{realm}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def save_batch(path: Path, records: list[dict]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(records, handle, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        import os

        os.fsync(handle.fileno())
    temporary_path.replace(path)


def load_batch(path: Path, expected_ids: list[str]) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Saved batch is not a JSON list: {path}")
    found_ids = [str(record.get("sample_id")) for record in records]
    if found_ids != expected_ids:
        raise ValueError(
            f"Saved batch sample IDs do not match the requested run: {path}; "
            f"found {found_ids}, expected {expected_ids}"
        )
    return records


def generate_batch(
    model,
    torch,
    species_ids: list[int],
    special_tokens: dict[str, int],
    max_new_codons: int,
    min_new_codons: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    autocast_context,
) -> tuple[list[list[int]], list[str]]:
    sos_id = int(special_tokens["sos"])
    eos_id = int(special_tokens["eos"])
    suppressed_ids = {
        sos_id,
        int(special_tokens["pad"]),
        int(special_tokens["ukn"]),
        int(special_tokens["msk"]),
    }
    batch_size = len(species_ids)
    generated = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)
    species = torch.tensor(species_ids, dtype=torch.long, device=device)[:, None]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    with torch.inference_mode(), autocast_context:
        for step in range(max_new_codons):
            sequence_input = generated[:, -model.config.block_size :]
            species_input = species.expand(-1, sequence_input.size(1))
            logits, _ = model(sequence_input, species_ids=species_input)
            logits = logits[:, -1, :] / temperature
            for token_id in suppressed_ids:
                logits[:, token_id] = -float("inf")
            if step < min_new_codons:
                logits[:, eos_id] = -float("inf")
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probabilities = torch.nn.functional.softmax(sorted_logits, dim=-1)
                cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
                sorted_remove = cumulative_probabilities > top_p
                sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
                sorted_remove[:, 0] = False
                remove = torch.zeros_like(sorted_remove).scatter(
                    1, sorted_indices, sorted_remove
                )
                logits[remove] = -float("inf")
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            next_token[finished] = eos_id
            generated = torch.cat((generated, next_token), dim=1)
            finished |= next_token[:, 0].eq(eos_id)
            if bool(finished.all()):
                break

    token_lists = []
    stop_reasons = []
    for row in generated[:, 1:].cpu().tolist():
        if eos_id in row:
            eos_position = row.index(eos_id)
            token_lists.append(row[:eos_position])
            stop_reasons.append("eos")
        else:
            token_lists.append(row[:max_new_codons])
            stop_reasons.append("max_length")
    return token_lists, stop_reasons


def main() -> None:
    args = parse_args()
    if args.samples_per_realm <= 0 or args.batch_size <= 0:
        raise ValueError("--samples-per-realm and --batch-size must be positive")
    if args.max_new_codons <= 0 or args.min_new_codons < 0:
        raise ValueError("Codon limits must be non-negative and max must be positive")
    if args.min_new_codons > args.max_new_codons:
        raise ValueError("--min-new-codons cannot exceed --max-new-codons")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be in the interval (0, 1]")

    import torch

    from model_virus import GPT, GPTConfig

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    meta = load_metadata(args.meta)
    counts = realm_species_counts(args.taxonomy_data, meta["species_vocab"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = dict(checkpoint["model_args"])
    if int(model_args["vocab_size"]) != int(meta["vocab_size"]):
        raise ValueError(
            "Checkpoint and tokenizer vocabulary sizes differ: "
            f"{model_args['vocab_size']} != {meta['vocab_size']}"
        )
    if int(model_args["species_vocab_size"]) != int(meta["species_vocab_size"]):
        raise ValueError(
            "Checkpoint and species vocabulary sizes differ: "
            f"{model_args['species_vocab_size']} != {meta['species_vocab_size']}"
        )
    model = GPT(GPTConfig(**model_args))
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=True)
    model.eval()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.to(args.device)
        autocast = lambda: torch.autocast(device_type="cuda", dtype=dtype)
    else:
        model.to(args.device)
        autocast = nullcontext

    args.output_dir.mkdir(parents=True, exist_ok=True)
    batches_dir = args.output_dir / "batches"
    if batches_dir.exists() and not args.resume and any(batches_dir.glob("*.json")):
        raise FileExistsError(
            f"Completed batches already exist in {batches_dir}. Use --resume to continue "
            "or choose a new --output-dir."
        )
    batches_dir.mkdir(parents=True, exist_ok=True)
    rna_path = args.output_dir / "generated_rna.fasta"
    dna_path = args.output_dir / "generated_dna.fasta"
    metadata_path = args.output_dir / "generated_metadata.csv"
    manifest_path = args.output_dir / "manifest.json"
    special_ids = {int(value) for value in meta["special_tokens"].values()}

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_iter": int(checkpoint.get("iter_num", -1)),
        "checkpoint_best_val_loss": float(checkpoint.get("best_val_loss", float("nan"))),
        "model_args": model_args,
        "meta": str(args.meta.resolve()),
        "taxonomy_data": str(args.taxonomy_data.resolve()),
        "realm_kingdom_mapping": {
            realm: sorted(kingdoms) for realm, kingdoms in REALM_KINGDOMS.items()
        },
        "samples_per_realm": args.samples_per_realm,
        "batch_size": args.batch_size,
        "max_new_codons": args.max_new_codons,
        "min_new_codons": args.min_new_codons,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
        "conditioning": "sequence-frequency-weighted species ID sampled within each realm",
    }
    if manifest_path.exists() and args.resume:
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous_manifest != manifest:
            raise ValueError(
                "The saved manifest does not match the requested run. Use the original "
                "parameters or choose a new --output-dir."
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    batch_paths = []
    for realm, species_counter in counts.items():
        population = list(species_counter)
        weights = [species_counter[item] for item in population]
        selected_species = random.Random(realm_seed(args.seed, realm)).choices(
            population, weights=weights, k=args.samples_per_realm
        )
        for offset in range(0, args.samples_per_realm, args.batch_size):
            batch_species = selected_species[offset : offset + args.batch_size]
            end = offset + len(batch_species)
            batch_path = batches_dir / f"{realm}_{offset:06d}_{end:06d}.json"
            batch_paths.append(batch_path)
            expected_ids = [
                f"{realm}_{sample_number:06d}"
                for sample_number in range(offset + 1, end + 1)
            ]
            if args.resume and batch_path.exists():
                load_batch(batch_path, expected_ids)
                print(f"[{realm}] resumed {end}/{args.samples_per_realm}")
                continue

            current_batch_seed = realm_seed(args.seed, f"{realm}:{offset}:{end}")
            torch.manual_seed(current_batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(current_batch_seed)
            token_lists, stop_reasons = generate_batch(
                model=model,
                torch=torch,
                species_ids=batch_species,
                special_tokens=meta["special_tokens"],
                max_new_codons=args.max_new_codons,
                min_new_codons=args.min_new_codons,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=args.device,
                autocast_context=autocast(),
            )
            batch_records = []
            for local_index, (species_id, tokens, stop_reason) in enumerate(
                zip(batch_species, token_lists, stop_reasons)
            ):
                sample_number = offset + local_index + 1
                sample_id = f"{realm}_{sample_number:06d}"
                rna = decode_codons(tokens, meta["itos"], special_ids)
                batch_records.append(
                    {
                        "sample_id": sample_id,
                        "realm": realm,
                        "model_species_id": species_id,
                        "codons": len(tokens),
                        "nucleotides": len(rna),
                        "stop_reason": stop_reason,
                        "rna": rna,
                    }
                )
            save_batch(batch_path, batch_records)
            print(f"[{realm}] generated {end}/{args.samples_per_realm}")

    rows = []
    with rna_path.open("w", encoding="ascii", newline="\n") as rna_handle, dna_path.open(
        "w", encoding="ascii", newline="\n"
    ) as dna_handle:
        for batch_path in batch_paths:
            batch_records = json.loads(batch_path.read_text(encoding="utf-8"))
            for record in batch_records:
                rna = record.pop("rna")
                dna = rna.replace("U", "T")
                rna_handle.write(f">{record['sample_id']}\n{rna}\n")
                dna_handle.write(f">{record['sample_id']}\n{dna}\n")
                rows.append(record)

    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[READY] Wrote {len(rows):,} generated sequences to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
