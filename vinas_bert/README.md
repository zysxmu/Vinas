# Vinas-BERT

Vinas-BERT is the encoder component of Vinas. It operates on codon-tokenized
viral coding sequences and incorporates taxonomic context during pre-training.

## Contents

| Path | Contents |
| --- | --- |
| `source/` | Model architecture, data loader and pre-training entry point |
| `data_processing/` | Viral CDS and taxonomic-context preprocessing |
| `data/` | Species mappings and metadata used to build taxonomic embeddings |
| `requirements.txt` | Python dependencies |

## Environment

Create an environment and install the Vinas-BERT dependencies:

```bash
cd vinas_bert
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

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

`extract_taxo_embeddings.py` generates `species_embeddings_biobert.pt` and
`species_embeddings_scibert.pt` locally. These derived binary files are not
stored in Git.

## Pre-training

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

Run the commands from the `vinas_bert` directory so that all relative paths
resolve within this component.
