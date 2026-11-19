# Vinas-GPT

Vinas-GPT is the species-conditioned autoregressive component of Vinas. The production model uses 24 transformer layers, 16 attention heads, a hidden size of 1,024 and a codon-level vocabulary.

## Code layout

- `model_virus.py`: pre-training model definition.
- `train_virus.py`: distributed pre-training entry point.
- `model_virus_sft.py`: model transfer and supervised fine-tuning definition.
- `train_virus_sft.py`: supervised fine-tuning entry point.
- `gptvirus_data.py`: shared vocabulary and data utilities.
- `config/`: production pre-training and fine-tuning configurations.
- `scripts/`: data preparation, Figure 1 sequence controls, validation and launch scripts.
- `tests/`: data-pipeline and checkpoint-transfer tests.

## Data preparation

Pre-training data are converted into memory-mapped token and species-index arrays:

```bash
python scripts/prepare_pretrain_data.py --help
```

Fine-tuning datasets are prepared independently and share the pre-trained vocabulary:

```bash
python scripts/prepare_sft_data.py --help
```

## Validation

Run the input and checkpoint checks before training:

```bash
python scripts/preflight.py pretrain --dataset virus-v3 --block-size 512 --skip-gpu
python scripts/preflight.py checkpoint --checkpoint /path/to/ckpt.pt
```

Run the unit tests from this directory:

```bash
python -m unittest discover -s tests -v
```

The Figure 1 generation and control workflows are provided in
`scripts/generate_figure1_sequences.py`, `scripts/prepare_figure1_controls.py`
and `scripts/run_figure1_esmfold.py`.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate_figure1_sequences.py \
  --checkpoint /path/to/vinas_gpt_checkpoint.pt \
  --meta /path/to/meta.pkl \
  --taxonomy-data /path/to/pretraining_taxonomy.csv \
  --output-dir artifacts/figure1/generated \
  --samples-per-realm 100 \
  --device cuda
```

## Training

The production pre-training configuration is `config/train_gptvirus_medium.py`. The fine-tuning configuration is `config/train_gptvirus_sft.py`; every fine-tuning task is initialized independently from the same pre-trained checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/run_pretrain.sh
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash scripts/run_sft.sh <dataset_name> <run_name>
```

The original GPTVirus implementation is maintained in `SWF-hao/GPTVirus`. The files in this directory collect the manuscript-relevant training path in one place. The original MIT license is retained in `LICENSE`.
