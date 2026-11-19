# Code for Vinas: Learning the language of viral coding sequences with Vinas

Vinas is a viral coding-sequence foundation-model framework with two
complementary components:

- **Vinas-BERT** is an encoder model with block-attention residuals and
  taxonomic context.
- **Vinas-GPT** is a species-conditioned autoregressive model with an
  independent supervised fine-tuning stage.

## Repository structure

| Path | Contents |
| --- | --- |
| [`vinas_bert/`](vinas_bert/) | Vinas-BERT preprocessing, model architecture and pre-training |
| [`vinas_gpt/`](vinas_gpt/) | Vinas-GPT preprocessing, pre-training, fine-tuning and generation |
| [`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md) | Checkpoint identities and SHA-256 digests |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

The two model families use separate environments and entry points. Detailed
instructions are provided in their respective directories:

- [Vinas-BERT documentation](vinas_bert/README.md)
- [Vinas-GPT documentation](vinas_gpt/README.md)

## Checkpoints

The verified Vinas-BERT and Vinas-GPT base-checkpoint identities are listed in
[`MODEL_WEIGHTS.md`](MODEL_WEIGHTS.md). The files are not stored in Git history
because of their size. Download locations and task-specific checkpoint
manifests will be added with the final model archive.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The Vinas-GPT implementation builds on the original GPTVirus codebase. The
corresponding MIT license is retained in `vinas_gpt/LICENSE`.

## Issues

Please use the GitHub issue tracker for questions about installation,
reproduction or data preparation.
