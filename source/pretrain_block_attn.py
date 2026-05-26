"""
Script for pre-training a CodonBERT model using Masked Language Model (MLM) Loss.

Uses an N-K sampling strategy for batch creation and supports multi-GPU
training with DDP.
"""

import os
import argparse
import json
import random
from functools import partial
from itertools import islice
from typing import Dict, List, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler
from sklearn.metrics import accuracy_score

from datasets import Dataset, IterableDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import BertProcessing

from transformers import (
    TrainingArguments,
    Trainer,
    TrainerCallback,
    PreTrainedTokenizerFast,
    BertConfig,
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
)
from transformers.modeling_outputs import ModelOutput

# Determine DDP (Distributed Data Parallel) environment
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
RANK = int(os.environ.get("RANK", 0))

# Pre-defined model architectures
MODEL_CONFIGS = {
    "base": {
        "hidden_size": 768,
        "inter_size": 3072,
        "num_heads": 12,
        "num_layers": 12,
    }
}


## --- Utility Functions --- ##

def is_main_process():
    """Check if the current process is the main one (rank 0)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def compute_metrics(eval_pred):
    """Compute MLM accuracy for evaluation."""
    logits, labels = eval_pred

    # 处理 logits 可能是 tuple 的情况
    if isinstance(logits, tuple):
        logits = logits[0]
    
    # 统一转换为 numpy
    if isinstance(logits, torch.Tensor):
        logits = logits.cpu().numpy()
    elif not isinstance(logits, np.ndarray):
        logits = np.array(logits)
    
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    elif not isinstance(labels, np.ndarray):
        labels = np.array(labels)
    
    # 展平：将 (batch, seq_len, vocab_size) 变成 (batch*seq_len, vocab_size)
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    elif logits.ndim > 3:
        logits = logits.reshape(-1, logits.shape[-1])
    
    # labels 也展平
    labels = labels.reshape(-1)
    
    # 预测
    mlm_preds = np.argmax(logits, axis=-1)
    
    # 创建 mask 忽略 padding（labels = -100）
    mask = labels != -100
    if np.sum(mask) == 0:
        return {"mlm_acc": 0.0}
    
    mlm_acc = accuracy_score(labels[mask], mlm_preds[mask])

    return {
        "mlm_acc": mlm_acc,
    }


## --- Tokenizer Definition --- ##

def build_codon_tokenizer() -> PreTrainedTokenizerFast:
    """Builds a WordLevel tokenizer for 64 codons."""
    lst_ele = list('AUGC')
    # Start with special tokens
    lst_voc = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
    
    # Add all 64 codons
    for a1 in lst_ele:
        for a2 in lst_ele:
            for a3 in lst_ele:
                lst_voc.append(f'{a1}{a2}{a3}')

    dic_voc = {token: i for i, token in enumerate(lst_voc)}
    
    tokenizer = Tokenizer(WordLevel(vocab=dic_voc, unk_token="[UNK]"))
    tokenizer.add_special_tokens(['[PAD]', '[CLS]', '[UNK]', '[SEP]', '[MASK]'])
    tokenizer.pre_tokenizer = Whitespace()  # Assumes codons are space-separated
    tokenizer.post_processor = BertProcessing(
        ("[SEP]", dic_voc['[SEP]']),
        ("[CLS]", dic_voc['[CLS]']),
    )

    bert_tokenizer_fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        do_lower_case=False,
        clean_text=False,
        tokenize_chinese_chars=False,
        strip_accents=False,
        unk_token='[UNK]',
        sep_token='[SEP]',
        pad_token='[PAD]',
        cls_token='[CLS]',
        mask_token='[MASK]'
    )
    return bert_tokenizer_fast


## --- Data Loading & Sampling (N-K Strategy) --- ##

# def nk_sample_generator(class_seq_dict, N, K, max_batches):
#     """
#     Core N-K sampling generator.
#     Yields samples by first picking N classes, then K samples from each.
#     """
#     all_classes = list(class_seq_dict.keys())
#     if not all_classes:
#         print(f"Warning: class_seq_dict is empty. Generator will yield nothing.")
#         return

#     for _ in range(max_batches):
#         try:
#             sampled_classes = random.sample(all_classes, N)
#         except ValueError:
#             # Not enough classes to sample N, sample with replacement
#             if not all_classes: continue # Safeguard
#             sampled_classes = random.choices(all_classes, k=N)
        
#         batch = []
#         for cls in sampled_classes:
#             seqs = class_seq_dict[cls]
#             if len(seqs) < K:
#                 # Sample with replacement if not enough sequences
#                 selected_seqs = random.choices(seqs, k=K)
#             else:
#                 selected_seqs = random.sample(seqs, K)
            
#             for seq in selected_seqs:
#                 batch.append({
#                     "seq": seq,
#                     "species": cls  # NCBI ID for embedding lookup
#                 })

#         if len(batch) == N * K:
#             # Flatten to yield sample-wise
#             for item in batch:
#                 yield item


# def simple_nk_generator(class_seq_dict, N, K, max_batches):
#     """Wrapper for the N-K generator."""
#     yield from nk_sample_generator(class_seq_dict, N, K, max_batches)


def generator_fn(class_seq_dict, batch_size, max_batches):
    """
    随机采样 generator
    """

    if is_main_process():
        print(f"Total batches (max_steps): {max_batches}. batch_size = {batch_size}")
        print(f"Random sampling mode")

    # 把所有序列收集到一个大列表
    all_sequences = []
    for cls, seqs in class_seq_dict.items():
        for seq in seqs:
            all_sequences.append({"seq": seq, "species": cls})

    # 随机打乱
    random.shuffle(all_sequences)

    # 每个 rank 独立采样 max_batches 个 batch 的数据
    total_samples_needed = max_batches * batch_size
    
    # 如果不够，重复采样（有放回）
    if len(all_sequences) < total_samples_needed:
        if is_main_process():
            print(f"Warning: Total sequences ({len(all_sequences)}) < needed ({total_samples_needed}), sampling with replacement")
        # 有放回采样
        for i in range(total_samples_needed):
            yield random.choice(all_sequences)
    else:
        # 无放回采样，按顺序取
        for i in range(total_samples_needed):
            yield all_sequences[i]

def encode_string(example, tokenizer, max_length):
    """Tokenize a single sequence string and format for the model."""
    encodings = tokenizer(
        example['seq'],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_special_tokens_mask=True
    )
    # Use 0 as token_type_ids
    encodings['token_type_ids'] = [0] * max_length
    encodings['species'] = example['species']
    
    return encodings

def load_and_split_data(data_path, val_ratio, test_ratio, min_samples, biobert_embeddings_path, scibert_embeddings_path, embedding_fusion, min_species_samples=0):
    """Loads the class_seq JSON and splits it into train/val/test dicts."""
    print(f"Loading data from {data_path}...")
    with open(data_path, "r", encoding="utf-8") as f:
        class_seq_dict = json.load(f)
    
    # Load precomputed species embeddings
    print(f"Loading precomputed BioBERT embeddings from {biobert_embeddings_path}...")
    try:
        import pickle
        # Try to load as torch file first
        try:
            biobert_embeddings = torch.load(biobert_embeddings_path, weights_only=False)
        except:
            # Fallback to pickle
            with open(biobert_embeddings_path, 'rb') as f:
                biobert_embeddings = pickle.load(f)
        # Convert numpy arrays to torch tensors
        for ncbi_id in biobert_embeddings:
            if not isinstance(biobert_embeddings[ncbi_id], torch.Tensor):
                biobert_embeddings[ncbi_id] = torch.tensor(biobert_embeddings[ncbi_id])
        print(f"Loaded {len(biobert_embeddings)} BioBERT embeddings")
    except Exception as e:
        print(f"Error loading BioBERT embeddings: {e}")
        print("Exiting...")
        raise
    
    print(f"Loading precomputed SciBERT embeddings from {scibert_embeddings_path}...")
    try:
        # Try to load as torch file first
        try:
            scibert_embeddings = torch.load(scibert_embeddings_path, weights_only=False)
        except:
            # Fallback to pickle
            with open(scibert_embeddings_path, 'rb') as f:
                scibert_embeddings = pickle.load(f)
        # Convert numpy arrays to torch tensors
        for ncbi_id in scibert_embeddings:
            if not isinstance(scibert_embeddings[ncbi_id], torch.Tensor):
                scibert_embeddings[ncbi_id] = torch.tensor(scibert_embeddings[ncbi_id])
        print(f"Loaded {len(scibert_embeddings)} SciBERT embeddings")
    except Exception as e:
        print(f"Error loading SciBERT embeddings: {e}")
        print("Exiting...")
        raise
    
    # Fuse embeddings
    print(f"Fusing embeddings using {embedding_fusion} method...")
    fused_embeddings = {}
    for ncbi_id in biobert_embeddings:
        if ncbi_id in scibert_embeddings:
            if embedding_fusion == "mean":
                # Average the embeddings
                fused = (biobert_embeddings[ncbi_id] + scibert_embeddings[ncbi_id]) / 2
            elif embedding_fusion == "concat":
                # Concatenate the embeddings
                fused = torch.cat([biobert_embeddings[ncbi_id], scibert_embeddings[ncbi_id]], dim=0)
            fused_embeddings[ncbi_id] = fused
    
    print(f"Fused embeddings for {len(fused_embeddings)} species")
    print(f"Fused embedding dimension: {fused_embeddings[list(fused_embeddings.keys())[0]].shape[0]}")

    
    # Load species mapping to convert NCBI Taxonomy ID to species name
    # species_mapping_path = "species_mapping.json"
    # ncbi_id_to_species = {}
    # if os.path.exists(species_mapping_path):
    #     print(f"Loading species mapping from {species_mapping_path}...")
    #     try:
    #         with open(species_mapping_path, "r", encoding="utf-8") as f:
    #             mapping = json.load(f)
    #             ncbi_id_to_species = mapping.get("ncbi_id_to_species", {})
    #         print(f"Loaded species mapping with {len(ncbi_id_to_species)} entries")
    #     except Exception as e:
    #         print(f"Warning: Failed to load species mapping: {e}")
    #         print("Using NCBI Taxonomy IDs directly.")
    # else:
    #     print(f"Warning: {species_mapping_path} not found. Using NCBI Taxonomy IDs directly.")
    #     print("Note: For better species embedding quality, run generate_species_mapping.py to generate species_mapping.json")
    
    train_dict, val_dict, test_dict = {}, {}, {}
    total_train, total_val, total_test = 0, 0, 0

    for cls, seqs in class_seq_dict.items():
        # cls is NCBI Taxonomy ID (string), convert to species name if mapping exists
        # species_name = cls
        # if ncbi_id_to_species and cls in ncbi_id_to_species:
        #     species_name = ncbi_id_to_species[cls]
        
        seqs = seqs.copy()
        random.shuffle(seqs)
        n = len(seqs)
        # 只保留序列数 ≥ 40 的物种（与标准残差一致）
        if n < 40:
            continue

        n_val = int(n * val_ratio)
        n_test = int(n *  test_ratio)
        n_train = n - n_val - n_test

        if min_species_samples > 0 and n < min_species_samples:
            continue

        
        # Filter: ensure val/test sets have at least min_samples (K)
        if n_val < min_samples or n_test < min_samples or n_train < min_samples:
            continue
        
        train_dict[cls] = seqs[:n_train]  # Keep NCBI ID as key for embedding lookup
        val_dict[cls] = seqs[n_train : n_train + n_val]
        test_dict[cls] = seqs[n_train + n_val :]
        
        total_train += n_train
        total_val += n_val
        total_test += n_test

    print(f"Data loaded. Total classes: {len(class_seq_dict)}")
    print(f"Filtered classes (with >= {min_samples} val/test samples): {len(train_dict)}")
    print(f"Total Train Samples: {total_train}")
    print(f"Total Val Samples:   {total_val}")
    print(f"Total Test Samples:  {total_test}")

    return train_dict, val_dict, test_dict, total_train, fused_embeddings


## --- Block Attention Residual Module (Kimi 2026) --- ##
class BlockAttentionResidualModule(torch.nn.Module):
    """
    块注意力残差模块
    只在块之间使用注意力，块内使用标准残差
    """
    def __init__(self, hidden_size=768, num_heads=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # 用于构建查询（当前块想要什么信息）
        self.query_proj = torch.nn.Linear(hidden_size, hidden_size)
        
        # 用于构建键值（历史块有什么信息）
        self.key_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.value_proj = torch.nn.Linear(hidden_size, hidden_size)
        
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.out_proj = torch.nn.Linear(hidden_size, hidden_size)
        
        # 可学习的门控参数，初始值很小，避免干扰初期训练
        self.gate = torch.nn.Parameter(torch.tensor(0.1))
    
    def forward(self, current_block_output, history_block_outputs):
        """
        Args:
            current_block_output: 当前块的输出 (B, S, H)
            history_block_outputs: 历史块的输出列表，每个元素是 (B, S, H)
        Returns:
            增强后的输出 (B, S, H)
        """
        if history_block_outputs is None or len(history_block_outputs) == 0:
            return current_block_output
        
        batch_size = current_block_output.size(0)
        seq_len = current_block_output.size(1)
        
        # 取 [CLS] token 代表整个块
        current_cls = current_block_output[:, 0, :]  # (B, H)
        
        # 收集所有历史块的 [CLS] token
        history_cls_list = [h[:, 0, :] for h in history_block_outputs]
        history_cls = torch.stack(history_cls_list, dim=1)  # (B, L, H)
        
        # 计算注意力
        query = self.query_proj(current_cls).unsqueeze(1)  # (B, 1, H)
        keys = self.key_proj(history_cls)                  # (B, L, H)
        values = self.value_proj(history_cls)              # (B, L, H)
        
        # 注意力分数
        scores = torch.matmul(query, keys.transpose(-2, -1))  # (B, 1, L)
        scores = scores / (self.hidden_size ** 0.5)
        weights = torch.nn.functional.softmax(scores, dim=-1)  # (B, 1, L)
        
        # 加权聚合
        weighted = torch.matmul(weights, values)  # (B, 1, H)
        weighted = weighted.squeeze(1)            # (B, H)
        
        # 扩展到序列长度
        weighted = weighted.unsqueeze(1).expand(-1, seq_len, -1)  # (B, S, H)
        
        # 输出投影和归一化
        output = self.out_proj(weighted)
        output = self.norm(output)
        
        # 门控残差：只加一小部分
        return current_block_output + self.gate * output

## --- Custom Model with Species Embedding --- ##

class BertWithSpeciesEmbedding(BertForMaskedLM):
    def __init__(self, config, species_embedding_dim=768):
        super().__init__(config)
        # Linear layer to project species embedding to match hidden size
        # self.species_embedding_proj = torch.nn.Linear(species_embedding_dim, config.hidden_size)
        
        # 块注意力残差模块 (Kimi 2026)
        self.block_attention = BlockAttentionResidualModule(config.hidden_size, num_heads=config.num_attention_heads)
        
        # 块大小：每 4 层一个块
        self.layers_per_block = 4
        self.num_blocks = config.num_hidden_layers // self.layers_per_block

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        species_embedding=None,
        labels=None,
        num_items_in_batch=None,
        **kwargs
    ):
        # 1. Get input embeddings
        if inputs_embeds is None:
            inputs_embeds = self.bert.embeddings(input_ids, position_ids=position_ids, token_type_ids=token_type_ids)

        # 2. Project species embedding to match hidden size
        if species_embedding is not None:
            # projected_species_embedding = self.species_embedding_proj(species_embedding)
            projected_species_embedding = species_embedding
            seq_len = inputs_embeds.shape[1]
            species_embedding_expanded = projected_species_embedding.unsqueeze(1).repeat(1, seq_len, 1)
            inputs_embeds = inputs_embeds + species_embedding_expanded

        # 3. 准备 extended_attention_mask（BERT 需要的格式）
        if attention_mask is not None:
            extended_attention_mask = attention_mask[:, None, None, :]
            extended_attention_mask = extended_attention_mask.to(dtype=inputs_embeds.dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(inputs_embeds.dtype).min
        else:
            extended_attention_mask = None

        # 4. 准备 head_mask
        if head_mask is None:
            head_mask = [None] * self.config.num_hidden_layers

        # 5. 分块处理 BERT encoder
        hidden_states = inputs_embeds
        block_outputs = []  # 存储每个块的输出（只存块最后一层）
        
        # 获取所有层
        layers = self.bert.encoder.layer
        
        for block_idx in range(self.num_blocks):
            start_idx = block_idx * self.layers_per_block
            end_idx = start_idx + self.layers_per_block
            
            # 块内：使用标准残差（BERT 自带的）
            for i in range(start_idx, end_idx):
                layer = layers[i]
                layer_output = layer(
                    hidden_states,
                    attention_mask=extended_attention_mask,
                    head_mask=head_mask[i],
                    output_attentions=False,
                )
                hidden_states = layer_output[0]
            
            # 块结束：保存当前块的输出
            block_outputs.append(hidden_states)
            
            # 块间：应用注意力残差（从历史块中聚合信息）
            if len(block_outputs) > 1:
                hidden_states = self.block_attention(hidden_states, block_outputs[:-1])

        # 6. Get sequence output
        sequence_output = hidden_states

        # 7. Compute MLM loss
        prediction_scores = self.cls(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = prediction_scores.view(-1, self.config.vocab_size)[active_loss]
                active_labels = labels.view(-1)[active_loss]
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))

        
        return ModelOutput(
            loss=loss,
            logits=prediction_scores,
            hidden_states=block_outputs if block_outputs else (),
            attentions=()
        )


## --- Custom Data Collator & Callback --- ##

class DynamicMLMDataCollator(DataCollatorForLanguageModeling):
    """
    Data collator with a dynamically adjustable mlm_probability.
    """
    def __init__(self, *args, initial_mlm_probability=0.15, max_mlm_probability=0.5, **kwargs):
        self.max_mlm_probability = max_mlm_probability
        self._mlm_probability = initial_mlm_probability
        super().__init__(*args, mlm_probability=initial_mlm_probability, **kwargs)

    @property
    def mlm_probability(self):
        return self._mlm_probability

    @mlm_probability.setter
    def mlm_probability(self, value):
        # Enforce the maximum probability limit
        self._mlm_probability = min(value, self.max_mlm_probability)
        # Update the parent class's property as well
        super(DynamicMLMDataCollator, self.__class__).mlm_probability.fset(self, self._mlm_probability)

    def set_mlm_probability(self, value):
        # Update both the instance variable and the parent class property
        self._mlm_probability = min(value, self.max_mlm_probability)
        # Directly set the parent class's mlm_probability
        super(DynamicMLMDataCollator, self).__class__.__bases__[0].mlm_probability.fset(self, self._mlm_probability)


class DynamicMLMProbabilityCallback(TrainerCallback):
    """
    A callback to linearly increase the MLM probability during training.
    """
    def __init__(self, data_collator, start=0.15, end=0.5, total_steps=10000):
        self.data_collator = data_collator
        self.start = start
        self.end = end
        self.total_steps = total_steps

    def on_step_end(self, args, state, control, **kwargs):
        # Linearly increase probability
        progress = min(state.global_step / self.total_steps, 1.0)
        new_prob = self.start + (self.end - self.start) * progress
        self.data_collator.set_mlm_probability(new_prob)
        
        # Optional: log the change
        # if state.global_step % 100 == 0 and is_main_process():
        #     print(f"[Step {state.global_step}] mlm_probability set to {self.data_collator.mlm_probability:.4f}")


class SpeciesEmbeddingDataCollator(DataCollatorForLanguageModeling):
    """
    Data collator that uses precomputed species embeddings.
    """
    def __init__(self, tokenizer, species_embeddings, mlm=True, mlm_probability=0.15):
        super().__init__(tokenizer=tokenizer, mlm=mlm, mlm_probability=mlm_probability)
        self.species_embeddings = species_embeddings
    def set_mlm_probability(self, value):
        """动态设置MLM概率"""
        self.mlm_probability = min(value, 0.5)
    def __call__(self, features):
        # 安全地获取species_id
        species_ids = []
        for f in features:
            if 'species' in f:
                species_ids.append(f['species'])
            elif 'species_id' in f:
                species_ids.append(f['species_id'])
            else:
                # 如果都没有，使用0作为默认值
                species_ids.append('0')
            f.pop('species', None)
            f.pop('species_id', None)
            f.pop('seq', None)
        # keep_keys = {'input_ids', 'attention_mask', 'special_tokens_mask',
                # 'token_type_ids', 'labels'}
        # print(extra_keys = list(f.keys() - keep_keys))
        # print(f.keys())


        # Get precomputed embeddings
        species_embeddings = []
        for species_id in species_ids:
            if species_id in self.species_embeddings:
                embedding = self.species_embeddings[species_id]
                
            else:
                # Use zero embedding as fallback
                embedding = torch.zeros(768)
            species_embeddings.append(embedding)
        species_embeddings = torch.stack(species_embeddings)
        # Let the parent collator handle the rest (masking, padding)
        batch = super().__call__(features)
        
        # Add species embeddings to the batch
        batch['species_embedding'] = species_embeddings
        
        return batch 


## --- Main Execution --- ##

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="CodonBERT Pre-training with MLM Loss and Species Embedding")
    
    # Data and Model Paths
    parser.add_argument("--train_data_path", type=str, required=True,
                        help="Path to the training data (class_seq.json)")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Directory to save model checkpoints")

    # Model Configuration
    parser.add_argument("--model_config_name", type=str, default="base", choices=MODEL_CONFIGS.keys(),
                        help="Name of the model config to use (e.g., 'base'")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Maximum sequence length")
    parser.add_argument("--biobert_embeddings_path", type=str, default="species_embeddings_biobert.pt",
                        help="Path to precomputed BioBERT species embeddings")
    parser.add_argument("--scibert_embeddings_path", type=str, default="species_embeddings_scibert.pt",
                        help="Path to precomputed SciBERT species embeddings")
    parser.add_argument("--embedding_fusion", type=str, default="mean", choices=["mean", "concat"],
                        help="Embedding fusion method: mean (average) or concat (concatenation)")

    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size per GPU")
    
    # Dynamic MLM
    parser.add_argument("--mlm_prob_start", type=float, default=0.15,
                        help="Initial MLM probability")
    parser.add_argument("--mlm_prob_end", type=float, default=0.5,
                        help="Final MLM probability (linearly scaled to this value)")

    # Training Hyperparameters
    parser.add_argument("--num_train_epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=10000,
                        help="Warmup steps for learning rate scheduler")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--log_steps", type=int, default=20,
                        help="Log metrics every N steps")
    parser.add_argument("--eval_steps_factor", type=int, default=1,
                        help="Evaluate every N * log_steps")
    parser.add_argument("--save_steps_factor", type=float, default=0,
                        help="Save every N * max_steps (0 = never, 0.1 = 10% of total steps)")
    parser.add_argument("--eval_samples", type=int, default=2000,
                        help="Number of samples to use for validation/testing")

    # Data Splitting
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Fraction of data for validation")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Fraction of data for testing")

    parser.add_argument("--min_species_samples", type=int, default=0,
                        help="Minimum samples per species (0 = no filter)")
    return parser.parse_args()


def main():
    """Main training and evaluation function."""
    args = parse_args()

    if is_main_process():
        os.makedirs(args.model_dir, exist_ok=True)
        print(f"World size: {WORLD_SIZE}, Rank: {RANK}")
        print(f"Model config: {args.model_config_name}")
        print(f"BioBERT embeddings path: {args.biobert_embeddings_path}")
        print(f"SciBERT embeddings path: {args.scibert_embeddings_path}")
        print(f"Embedding fusion method: {args.embedding_fusion}")
        
    # 1. Build Tokenizer
    bert_tokenizer_fast = build_codon_tokenizer()
    vocab_size = bert_tokenizer_fast.vocab_size
    print(f"Tokenizer built. Vocab size: {vocab_size}")

    # 2. Load and Split Data
    bs_train = args.batch_size
    bs_valtest = args.batch_size 
    min_samples_k = 4

    train_dict, val_dict, test_dict, total_train_samples, species_embeddings = load_and_split_data(
        args.train_data_path,
        args.val_ratio,
        args.test_ratio,
        min_samples_k,
        args.biobert_embeddings_path,
        args.scibert_embeddings_path,
        args.embedding_fusion,
        args.min_species_samples 
    )

    # 4. Calculate Training Steps
    total_iterations = (total_train_samples * args.num_train_epochs) / (bs_train * WORLD_SIZE)
    max_steps = int(total_iterations)
    
    if args.save_steps_factor > 0:
        save_steps = int(max_steps * args.save_steps_factor)
        save_strategy = "steps"
    else:
        save_steps = 0
        save_strategy = "no"

    if is_main_process():
        print(f"Total train samples: {total_train_samples}, Epochs: {args.num_train_epochs}")
        print(f"Batch size per GPU: {bs_train}")
        print(f"Total iterations: {total_iterations:.0f}, Max steps (global): {max_steps}")
        print(f"Save strategy: {save_strategy}, Save steps: {save_steps}")

    # 5. Create Datasets
    
    # Create the tokenization function with fixed tokenizer and max_length
    encode_fn = partial(encode_string, 
                        tokenizer=bert_tokenizer_fast, 
                        max_length=args.max_length)

    # A. Train Dataset (Streaming IterableDataset)
    train_generator = IterableDataset.from_generator(
        generator_fn,
        gen_kwargs={
            "class_seq_dict": train_dict,
            "batch_size": args.batch_size,
            "max_batches": max_steps
        }
    )
    train_padded_generator = train_generator.map(encode_fn, batched=False)

        # B. Eval/Test Datasets (Fixed-size in-memory Datasets) - 随机采样版本
    if is_main_process():
        print(f"Creating fixed val/test datasets with {args.eval_samples} samples each...")
    
    # 验证集：收集所有样本，随机采样
    all_val_samples = []
    for cls, seqs in val_dict.items():
        for seq in seqs:
            all_val_samples.append({"seq": seq, "species": cls})
    
    random.shuffle(all_val_samples)
    eval_samples = all_val_samples[:args.eval_samples]
    eval_samples = [encode_fn(x) for x in eval_samples]
    eval_dataset = Dataset.from_list(eval_samples)
    
    # 测试集：收集所有样本，随机采样
    all_test_samples = []
    for cls, seqs in test_dict.items():
        for seq in seqs:
            all_test_samples.append({"seq": seq, "species": cls})
    
    random.shuffle(all_test_samples)
    test_samples = all_test_samples[:args.eval_samples]
    test_samples = [encode_fn(x) for x in test_samples]
    test_dataset = Dataset.from_list(test_samples)
    
    if is_main_process():
        print(f"Created eval_dataset ({len(eval_dataset)} samples) and test_dataset ({len(test_dataset)} samples)")


    # 6. Define Model
    model_params = MODEL_CONFIGS[args.model_config_name]
    model_config = BertConfig(
        vocab_size=vocab_size,
        max_position_embeddings=args.max_length,
        num_hidden_layers=model_params["num_layers"],
        num_attention_heads=model_params["num_heads"],
        hidden_size=model_params["hidden_size"],
        intermediate_size=model_params["inter_size"],
        type_vocab_size=2  # Only 2 types: [CLS] and [SEP]
    )
    
    # Determine species embedding dimension from the first embedding
    species_embedding_dim = 768  # Default
    if species_embeddings:
        first_embedding = species_embeddings[list(species_embeddings.keys())[0]]
        species_embedding_dim = first_embedding.shape[0]
    
    model = BertWithSpeciesEmbedding(model_config, species_embedding_dim=species_embedding_dim)
    if is_main_process():
        print(f"Model created with {model.num_parameters() / 1e6:.2f} M parameters.")
        print(f"Species embedding dimension: {species_embedding_dim}")

    # 7. Define Collator and Callback
    data_collator = SpeciesEmbeddingDataCollator(
        tokenizer=bert_tokenizer_fast,
        species_embeddings=species_embeddings,
        mlm=True,
        mlm_probability=args.mlm_prob_start
    )

    dynamic_mlm_callback = DynamicMLMProbabilityCallback(
        data_collator=data_collator,
        start=args.mlm_prob_start,
        end=args.mlm_prob_end,
        total_steps=max_steps
    )

    # 8. Define Training Arguments
    training_args = TrainingArguments(
        optim='adamw_torch',
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_steps=max_steps,
        per_device_train_batch_size=bs_train,
        per_device_eval_batch_size=bs_valtest,
        eval_strategy="steps",
        eval_steps=args.log_steps * args.eval_steps_factor,
        logging_steps=args.log_steps,
        save_steps=save_steps,
        save_strategy=save_strategy,
        load_best_model_at_end=False,
        output_dir=args.model_dir,
        overwrite_output_dir=True,
        save_total_limit=10,
        fp16=True,
        dataloader_num_workers=0,  # IterableDataset often works best with 0
        ddp_backend='nccl' if WORLD_SIZE > 1 else None,
        local_rank=RANK if WORLD_SIZE > 1 else -1,
        eval_accumulation_steps=4,
        remove_unused_columns=False,  # 保留 species 等字段，供 collator 使用
        report_to="none", # Disable wandb/etc. unless specified
        disable_tqdm=True,  # 禁用进度条，避免刷屏日志
    )

    # 9. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_padded_generator,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[dynamic_mlm_callback]
    )

    # 10. Train and Evaluate
    print("Starting training...")
    trainer.train()
    
    if is_main_process():
        print("Training finished.")
        # 跳过评估，直接保存模型
        print("Saving model...")
        
        # Save final model
        trainer.save_model(os.path.join(args.model_dir, "final_model"))
        bert_tokenizer_fast.save_pretrained(os.path.join(args.model_dir, "final_model"))
        print(f"Final model saved at {os.path.join(args.model_dir, 'final_model')}")


if __name__ == "__main__":
    main()
