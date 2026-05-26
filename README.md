# NuWa-Attn: mRNA Language Model with Block Attention Residuals

## 1. Basic Information

### Project Overview
An mRNA sequence pre-training model based on the NUWA architecture, integrating  attention residual mechanism.

**Key Features:**
- Species embedding fusion (BioBERT + SciBERT)
- Block Attention Residual Module implementation
- Multi-GPU distributed training support (DDP)
- Dynamic MLM probability (linearly increasing from 0.15 to 0.5)

### Requirements
- Python 3.10 or higher
- CUDA 12.0 or higher (if using GPU)
- Recommended GPU memory ≥ 16GB (for base model)

### Installation

```bash
conda create -n nuwa_env python=3.10
conda activate nuwa_env

# Install dependencies
pip install -r requirements.txt
```

## 2. Usage

### Basic Command (2 GPUs, nohup background)

```bash
export CUDA_VISIBLE_DEVICES=6,7
export TOKENIZERS_PARALLELISM=false

nohup torchrun --nproc_per_node=2 --master_port=29599 source/pretrain_block_attn.py \
    --train_data_path output_step3.json \
    --model_dir ./models_attn \
    --biobert_embeddings_path data/species_embeddings_biobert.pt \
    --scibert_embeddings_path data/species_embeddings_scibert.pt \
    --embedding_fusion mean \
    --num_train_epochs 100 \
    --learning_rate 1e-4 \
    --warmup_steps 10000 \
    --batch_size 16 \
    --max_length 1024 \
    --log_steps 50 \
    --save_steps_factor 0.1 \
    --eval_steps_factor 20 \
    --val_ratio 0.2 \
    --test_ratio 0.1 \
    2>&1 | tee train.log
```
## 3. Model Saving Path
After training, the model is saved in the directory specified by --model_dir:

- **Final Model**: Saved in `{model_dir}/final_model/`
  - `pytorch_model.bin`: Model weights
  - `config.json`: Model configuration
  - `tokenizer.json`: Tokenizer file

- **Checkpoints** (if `--save_steps_factor` is set): Saved in `{model_dir}/checkpoint-{step}/`

## 4. Data Preparation

The training data format is JSON organized by species (see section 5). To prepare this JSON file from raw genome data, follow the steps below:
<!-- 
### Step 1: Extract sequences and taxonomy

```bash
python data_processing/process_fna_taxonomy.py <input_dir> <output_file> <taxonomy_csv>
```

**Arguments:**
| Argument | Description |
|---|---|
| `input_dir` | Directory containing `.fna` files |
| `output_file` | Output TXT file path |
| `taxonomy_csv` | CSV file with taxonomy info (columns: Accession, Tax_ID, superkingdom, kingdom, phylum, class, order, family, genus, species, Strain) |

**Example:**
```bash
python data_processing//process_fna_taxonomy.py \
    /path/to/your/data \
    /path/to/your/output_step1.txt \
    /path/to/your/filtered_species.csv
``` -->

### Step 1: Convert to JSON format

```bash
python data_processing//ocessing/process_data_memEffi.py "./data/output_step1.txt" "./data/output_step2.json"
```

This step also generates `species_mapping.json`, which contains the species-to-ID mapping and full taxonomic information for each species.

### Step 2: Extract species embeddings (SciBERT + BioBERT)

Uses the `species_mapping.json` from Step 2 to encode taxonomic information as dense vectors. Embeddings are aligned with the species IDs from Step 2.

```bash
# Optional: use HuggingFace mirror if the Hub is inaccessible
export HF_ENDPOINT=https://hf-mirror.com

python data_processing//extract_taxo_embeddings.py \
    ./data/species_mapping.json \
    --output_dir ./data \
    --cache_dir ./models \
    --device cuda
```

**Output:**
| File | Description |
|---|---|
| `data/species_embeddings_scibert.pt` | (N, 768) SciBERT mean-pooled embeddings |
| `data/species_embeddings_biobert.pt` | (N, 768) BioBERT mean-pooled embeddings |
| `data/species_metadata.csv` | Species-to-ID correspondence for verification |

**How it works:**
- Reads `species_mapping.json` (no re-scanning of raw data)
- Constructs a multi-sentence natural language description for each species:
  > Escherichia phage K1H is a virus classified within the Kagunavirus genus. It belongs to the Caudoviricetes class of the Uroviricota phylum. This virus is a member of the Viruses kingdom.
- Encodes descriptions with SciBERT and BioBERT using **mean pooling**
- Saves embeddings in the same alphabetical order as `CLASS_TO_ID` from Step 2, so `embeddings[CLASS_TO_ID["species_name"]]` indexes correctly

**Usage in training:**
```bash
--biobert_embeddings_path data/species_embeddings_biobert.pt \
--scibert_embeddings_path data/species_embeddings_scibert.pt
```

### Step 3: Final processing

```bash
python data_processing/process_data_class2rna_memEffi.py \
    ./data/output_step2.json \
    ./data/output_step3.json \
    --tmp_dir tmp_class_data
```

The final output_step3.json is ready for pretraining.

Alternative: Use preprocessed data
If you already have a JSON file in the correct format (species ID as key, codon sequences as values, space-separated codons), you can skip the steps above and directly use it for training.


## 5. Data Loading

### Data Format

The data file is in JSON format, organized by species:

```json
{
  "9606": [
    "AUG GCU UCA AAG CCU",
    "AUG GCA UCU AAA CCA"
  ],
  "10090": [
    "AUG GCU UCA AAA CCU"
  ]
}
```

- **Key**: NCBI Taxonomy ID (e.g., 9606 = Human, 10090 = Mouse)
- **Value**: List of codon sequences
- **Sequence Format**: Codons must be space-separated, e.g., `"AUG GCU UCA"`

### Data Loading Process

The code automatically performs the following steps:

```python
# 1. Load JSON file
with open(data_path, "r") as f:
    class_seq_dict = json.load(f)

# 2. Iterate over species
for species_id, sequences in class_seq_dict.items():
    # 3. Randomly shuffle sequences for this species
    random.shuffle(sequences)
    
    # 4. Filter out species with insufficient sequences
    if len(sequences) < 40:
        continue  # Skip this species
    
    # 5. Split into train/val/test sets
    n = len(sequences)
    n_val = int(n * val_ratio)   # 20% validation
    n_test = int(n * test_ratio)  # 10% test
    n_train = n - n_val - n_test
    
    train_dict[species_id] = sequences[:n_train]
    val_dict[species_id] = sequences[n_train:n_train + n_val]
    test_dict[species_id] = sequences[n_train + n_val:]
```

### Modifying the Filter Threshold

To change the filtering condition, modify the corresponding line in the code:

```python
# In the load_and_split_data function
if n < 40:  # Change 40 to another value, e.g., 200 or 100
    continue
**Note**: The filter threshold 40 ensures each species has enough samples for validation (20%) and test (10%) splits (40 × 0.2 = 8 ≥ 4, 40 × 0.1 = 4 ≥ 4).
