#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoTokenizer, EsmForProteinFolding


GROUP_FILES = {
    "generated": "generated.faa",
    "natural": "natural.faa",
    "codon_scrambled": "codon_scrambled.faa",
}


def read_fasta(path):
    name = None
    chunks = []
    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--protein-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    protein_dir = Path(args.protein_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if output.exists() and output.stat().st_size:
        with output.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    completed.add((row["group"], row["sequence_id"]))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True
    )
    model = EsmForProteinFolding.from_pretrained(
        args.model, local_files_only=True, low_cpu_mem_usage=True
    ).eval()
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(args.chunk_size)
    model.cuda()

    fields = [
        "group", "realm", "sequence_id", "length_aa",
        "mean_plddt", "mean_plddt_100", "ptm", "status", "error",
    ]
    write_header = not output.exists() or output.stat().st_size == 0

    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
            handle.flush()

        for group, filename in GROUP_FILES.items():
            fasta = protein_dir / filename
            if not fasta.exists():
                raise FileNotFoundError(fasta)
            records = list(read_fasta(fasta))
            if args.limit is not None:
                records = records[: args.limit]

            for index, (sequence_id, sequence) in enumerate(records, 1):
                if (group, sequence_id) in completed:
                    print(f"[{group}] {index}/{len(records)} skip {sequence_id}", flush=True)
                    continue

                sequence = sequence.upper().replace("*", "")
                row = {
                    "group": group,
                    "realm": sequence_id.split("_", 1)[0],
                    "sequence_id": sequence_id,
                    "length_aa": len(sequence),
                    "mean_plddt": "",
                    "mean_plddt_100": "",
                    "ptm": "",
                    "status": "error",
                    "error": "",
                }
                inputs = None
                outputs = None

                try:
                    inputs = tokenizer(
                        [sequence], return_tensors="pt",
                        add_special_tokens=False,
                    )
                    inputs = {key: value.cuda() for key, value in inputs.items()}
                    with torch.inference_mode():
                        outputs = model(**inputs)

                    atom_mask = outputs.atom37_atom_exists.float()
                    mean_plddt = (
                        (outputs.plddt.float() * atom_mask).sum()
                        / atom_mask.sum().clamp_min(1)
                    ).item()
                    ptm = outputs.ptm.float().reshape(-1)[0].item()
                    row.update({
                        "mean_plddt": f"{mean_plddt:.6f}",
                        "mean_plddt_100": f"{mean_plddt * 100.0:.4f}",
                        "ptm": f"{ptm:.6f}",
                        "status": "ok",
                    })
                    completed.add((group, sequence_id))
                    print(
                        f"[{group}] {index}/{len(records)} {sequence_id} "
                        f"L={len(sequence)} pLDDT={mean_plddt:.4f} pTM={ptm:.4f}",
                        flush=True,
                    )
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"[:500]
                    print(
                        f"[{group}] ERROR {sequence_id}: {row['error']}",
                        flush=True,
                    )
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()

                writer.writerow(row)
                handle.flush()
                if inputs is not None:
                    del inputs
                if outputs is not None:
                    del outputs

    print(f"[READY] {output}", flush=True)


if __name__ == "__main__":
    main()
