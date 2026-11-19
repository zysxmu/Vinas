# Official code for Vinas: Learning the language of viral coding sequences with Vinas

Vinas is a viral coding-sequence foundation-model framework with two
complementary components:

- **Vinas-BERT**, an encoder model with block-attention residuals and
  taxonomic context.
- **Vinas-GPT**, a species-conditioned autoregressive model with an independent
  supervised fine-tuning stage.

## Environment

Create a Python environment and install the Vinas-BERT dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Vinas-GPT was developed in a separate training environment:

```bash
pip install -r vinas_gpt/requirements-server.txt
```

## Repository structure

| Path | Contents |
| --- | --- |
| `source/` | Vinas-BERT architecture, data loader and pre-training entry point |
| `data_processing/` | Viral CDS and taxonomic-context preprocessing |
| `vinas_gpt/` | Vinas-GPT pre-training, fine-tuning, generation and tests |
| `paper/` | Manuscript result tables, analysis code and Figure 2 plotting script |
| `MODEL_WEIGHTS.md` | Checkpoint identities and SHA-256 digests |
| `REPRODUCIBILITY.md` | Reproduction commands and release checklist |

## Vinas-BERT pre-training

### 1. Prepare the data

The preprocessing workflow converts viral CDS records and their taxonomy into
the species-organized codon data used for pre-training:

```bash
python data_processing/process_fna_taxonomy.py \
  /path/to/cds_files \
  data/output_step1.txt \
  /path/to/taxonomy.csv

python data_processing/process_data_memEffi.py \
  data/output_step1.txt \
  data/output_step2.jsonl

python data_processing/extract_taxo_embeddings.py \
  data/species_mapping.json \
  --output_dir data \
  --device cuda

python data_processing/process_data_class2rna_memEffi.py \
  data/output_step2.jsonl \
  data/output_step3.json \
  --tmp_dir data/tmp_class_data
```

### 2. Run pre-training

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  source/pretrain_block_attn.py \
  --train_data_path data/output_step3.json \
  --model_dir models/vinas_bert \
  --model_config_name base \
  --biobert_embeddings_path data/species_embeddings_biobert.pt \
  --scibert_embeddings_path data/species_embeddings_scibert.pt \
  --embedding_fusion mean \
  --max_length 1024 \
  --batch_size 16 \
  --learning_rate 1e-4 \
  --warmup_steps 10000 \
  --num_train_epochs 100 \
  --mlm_prob_start 0.15 \
  --mlm_prob_end 0.5
```

## Vinas-GPT pre-training and fine-tuning

Vinas-GPT uses codon tokens and species identifiers. Pre-training and each
fine-tuning task have independent configuration files and launch scripts.

```bash
cd vinas_gpt

python scripts/prepare_pretrain_data.py --help
python scripts/prepare_sft_data.py --help

python scripts/preflight.py pretrain \
  --dataset virus-v3 \
  --block-size 512 \
  --skip-gpu

CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/run_pretrain.sh
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash scripts/run_sft.sh <dataset_name> <run_name>
```

The model architecture and the two-stage training protocol are described in
[`vinas_gpt/README.md`](vinas_gpt/README.md).

## Viral sequence generation

The Figure 1 generation workflow samples realm-stratified viral coding
sequences from a Vinas-GPT checkpoint:

```bash
cd vinas_gpt

CUDA_VISIBLE_DEVICES=0 python scripts/generate_figure1_sequences.py \
  --checkpoint /path/to/vinas_gpt_checkpoint.pt \
  --meta /path/to/meta.pkl \
  --taxonomy-data /path/to/pretraining_taxonomy.csv \
  --output-dir artifacts/figure1/generated \
  --samples-per-realm 100 \
  --device cuda
```

Natural and nucleotide-scrambled controls are prepared with
`scripts/prepare_figure1_controls.py`. The ESMFold evaluation entry point is
`scripts/run_figure1_esmfold.py`.

## Checkpoints

The verified Vinas-BERT and Vinas-GPT base-checkpoint identities are listed in
[`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md). The files are not stored in Git history
because of their size. Download locations and task-specific checkpoint
manifests will be added with the final model archive.

## Manuscript analyses

Selected aggregate results and their data sources are documented in
[`paper/README.md`](paper/README.md). Figure 2 can be regenerated from the
included tables:

```bash
cd paper
pip install -r requirements.txt
python figure2.py
```

The frozen-feature Vinas-GPT annotation analysis is in
`paper/analysis/vinas_gpt_annotation/`.

## Reproducibility

The repository includes data-pipeline and checkpoint-transfer regression tests:

```bash
cd vinas_gpt
python -m unittest discover -s tests -v
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the code-to-result map and
the remaining model and data release items.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The Vinas-GPT implementation builds on the original GPTVirus codebase. The
corresponding MIT license is retained in `vinas_gpt/LICENSE`. Dataset-specific
citations for the manuscript benchmarks are listed in `paper/README.md`.

## Issues

Please use the GitHub issue tracker for questions about installation,
reproduction or data preparation.
