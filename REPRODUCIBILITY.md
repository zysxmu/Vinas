# Reproducibility

This document maps the released code to the principal Vinas workflows and
records the materials that accompany the final model and data archive.

## Code-to-result map

| Workflow | Entry point | Released inputs or records |
| --- | --- | --- |
| Vinas-BERT pre-training | `source/pretrain_block_attn.py` | Preprocessing utilities and taxonomic embeddings |
| Vinas-GPT pre-training | `vinas_gpt/train_virus.py` | Production configuration and launch script |
| Vinas-GPT fine-tuning | `vinas_gpt/train_virus_sft.py` | Fine-tuning configuration and launch script |
| Figure 1 generation | `vinas_gpt/scripts/generate_figure1_sequences.py` | Generation and matched-control utilities |
| Figure 2 | `paper/figure2.py` | Aggregate and split-level CSV tables |
| Figure 5 | Manuscript evaluation workflows | Aggregate CSV tables and dataset citations |
| Supplementary Vinas-GPT annotation | `paper/analysis/vinas_gpt_annotation/` | Frozen-analysis and statistics-checking code |

## Validation

Run the Vinas-GPT regression tests from the repository root:

```bash
cd vinas_gpt
python -m unittest discover -s tests -v
```

Run the Vinas-GPT preflight checks before launching a training job:

```bash
python scripts/preflight.py pretrain \
  --dataset virus-v3 \
  --block-size 512 \
  --skip-gpu
```

Regenerate Figure 2 from the released aggregate tables:

```bash
cd paper
python figure2.py
```

## Model identity

`MODEL_WEIGHTS.md` records the byte size and SHA-256 digest of each verified
base checkpoint. These digests provide a stable link between the manuscript
results and the separately distributed model files.

## Final archive contents

The final public archive will add the following materials without placing
large binaries in ordinary Git history:

- Download locations for the verified Vinas-BERT and Vinas-GPT checkpoints.
- Task-specific checkpoint manifests, including the source commit and digest.
- The pre-training accession manifest and preprocessing metadata.
- Per-sample predictions and split manifests for the released downstream tasks.

Source datasets remain subject to their original licenses and redistribution
terms.
