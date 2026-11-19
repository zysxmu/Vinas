# Vinas

Code and selected result tables for *Learning the language of viral coding sequences with Vinas*.

Vinas contains two complementary viral coding-sequence language models:

- **Vinas-BERT**, an encoder model with block-attention residuals and taxonomic context.
- **Vinas-GPT**, a species-conditioned autoregressive model with an independent supervised fine-tuning stage.

## Repository structure

| Path | Contents |
| --- | --- |
| `source/` | Vinas-BERT model, data loader and pre-training entry point |
| `data_processing/` | Vinas-BERT preprocessing and taxonomic embedding utilities |
| `vinas_gpt/` | Vinas-GPT architecture, pre-training, fine-tuning and data preparation code |
| `paper/` | Selected manuscript result tables, analysis code and Figure 2 plotting script |
| `MODEL_WEIGHTS.md` | Checkpoint identities and publication status |

## Installation

Vinas-BERT and Vinas-GPT use separate dependency files because they were developed in different training environments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Vinas-GPT:

```bash
pip install -r vinas_gpt/requirements-server.txt
```

## Vinas-BERT

The Vinas-BERT implementation is in `source/`. The pre-training entry point is:

```bash
python source/pretrain_block_attn.py --help
```

The preprocessing utilities in `data_processing/` build the sequence input and the aligned taxonomic embeddings used during pre-training.

## Vinas-GPT

The Vinas-GPT implementation and its two-stage training workflow are documented in `vinas_gpt/README.md`. The production configurations are:

- `vinas_gpt/config/train_gptvirus_medium.py` for pre-training.
- `vinas_gpt/config/train_gptvirus_sft.py` for supervised fine-tuning.

## Manuscript results

The `paper/` directory contains selected aggregate results and the analysis code currently available for the manuscript. Dataset provenance and evaluation details are documented there and in the supplementary information.

## Models and data

Model checkpoints and pre-training corpora are not stored in the Git history. Checkpoint sizes and SHA-256 identities are listed in `MODEL_WEIGHTS.md`. Data redistribution remains subject to the terms of the original resources.

## Citation

Citation metadata are provided in `paper/CITATION.cff`.
