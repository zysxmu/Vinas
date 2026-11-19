# Vinas: Learning the language of viral coding sequences

This repository contains the official implementation of **Vinas**, a
foundation-model framework for learning from viral coding sequences. Vinas
combines an encoder model for sequence representation with an autoregressive
model for conditional viral sequence generation.

## Model overview

| Model | Architecture | Primary use |
| --- | --- | --- |
| **Vinas-BERT** | Codon-level encoder with block-attention residuals and taxonomic context | Viral CDS representation and downstream sequence analysis |
| **Vinas-GPT** | Species-conditioned autoregressive transformer | Viral CDS modeling, supervised adaptation and sequence generation |

Both models operate on codon-level sequence representations. Vinas-BERT learns
contextual embeddings from viral CDSs, whereas Vinas-GPT models their
generative distribution and supports task-specific fine-tuning.

## Repository structure

```text
Vinas/
├── vinas_bert/          # Vinas-BERT model, preprocessing and pre-training
├── vinas_gpt/           # Vinas-GPT pre-training, fine-tuning and generation
├── CITATION.cff
└── README.md
```

The two model families use separate environments and entry points. Their full
documentation is available in
[`vinas_bert/README.md`](vinas_bert/README.md) and
[`vinas_gpt/README.md`](vinas_gpt/README.md).

## Vinas-BERT

Vinas-BERT converts viral CDSs into codon tokens and incorporates species-level
taxonomic context during masked-language-model pre-training.

### Installation

```bash
cd vinas_bert
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data preparation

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

### Pre-training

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
  --num_train_epochs 100
```

## Vinas-GPT

Vinas-GPT is a species-conditioned autoregressive model. The repository
includes the codon vocabulary, pre-training workflow, independent supervised
fine-tuning stage and sequence-generation entry point.

### Installation and data preparation

```bash
cd vinas_gpt
pip install -r requirements-server.txt

python scripts/prepare_pretrain_data.py --help
python scripts/prepare_sft_data.py --help
python scripts/preflight.py pretrain \
  --dataset virus-v3 \
  --block-size 512 \
  --skip-gpu
```

### Pre-training and fine-tuning

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/run_pretrain.sh

CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash scripts/run_sft.sh <dataset_name> <run_name>
```

### Sequence generation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate_sequences.py \
  --checkpoint /path/to/vinas_gpt_checkpoint.pt \
  --meta /path/to/meta.pkl \
  --taxonomy-data /path/to/pretraining_taxonomy.csv \
  --output-dir artifacts/generated \
  --samples-per-realm 100 \
  --device cuda
```

## Tests

The Vinas-GPT directory includes regression tests for data preparation and
checkpoint transfer:

```bash
cd vinas_gpt
python -m unittest discover -s tests -v
```

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). The manuscript
citation will be added after publication.

## Acknowledgements

The Vinas-GPT implementation builds on
[`SWF-hao/GPTVirus`](https://github.com/SWF-hao/GPTVirus). The corresponding MIT
license is retained in `vinas_gpt/LICENSE`.

## Issues

Please use the GitHub issue tracker for questions about installation, data
preparation or model training.
