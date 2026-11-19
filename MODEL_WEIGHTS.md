# Model checkpoints

The manuscript uses the following locally archived base checkpoints. They are not committed to the Git repository because both exceed GitHub's ordinary file-size limit.

| Model | Format | Size (bytes) | SHA-256 | Verified manuscript use |
| --- | --- | ---: | --- | --- |
| Vinas-BERT | `model.safetensors` | 355,436,928 | `5d74937538cb75e045ace74f674751c442a6182dd8f5ed54e79fe29e33eff194` | Frozen encoder verified against the archived Health-analysis records. |
| Vinas-GPT | `ckpt.pt` | 3,812,453,144 | `55b60b85ac8407fc8db5d3bb87a6c7a695e9b4e991ad41332344b837833ac6e1` | Pre-trained base model identified in the supplementary model mapping and the Figure S6 historical run record. |

Task-specific checkpoints will be released with their run manifests in the final model archive. Each record will include the repository commit, source-data version, preprocessing command and SHA-256 digest.
