"""
数据加载模块：tokenizer构建、数据加载和分割、N-K采样
"""
import os
import json
import random
from functools import partial

import torch
from datasets import Dataset, IterableDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import BertProcessing
from transformers import PreTrainedTokenizerFast


def build_codon_tokenizer() -> PreTrainedTokenizerFast:
    """构建Codon tokenizer（64个密码子 + 特殊token）"""
    lst_ele = list('AUGC')
    lst_voc = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
    
    for a1 in lst_ele:
        for a2 in lst_ele:
            for a3 in lst_ele:
                lst_voc.append(f'{a1}{a2}{a3}')

    dic_voc = {token: i for i, token in enumerate(lst_voc)}
    
    tokenizer = Tokenizer(WordLevel(vocab=dic_voc, unk_token="[UNK]"))
    tokenizer.add_special_tokens(['[PAD]', '[CLS]', '[UNK]', '[SEP]', '[MASK]'])
    tokenizer.pre_tokenizer = Whitespace()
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


def load_and_split_data(data_path, val_ratio, test_ratio, min_samples, 
                        biobert_embeddings_path, scibert_embeddings_path, 
                        embedding_fusion, min_species_samples=0):
    """加载数据并分割为 train/val/test"""
    print(f"Loading data from {data_path}...")
    with open(data_path, "r", encoding="utf-8") as f:
        class_seq_dict = json.load(f)
    
    # 加载预计算的物种embeddings
    print(f"Loading BioBERT embeddings from {biobert_embeddings_path}...")
    try:
        import pickle
        try:
            biobert_embeddings = torch.load(biobert_embeddings_path)
        except:
            with open(biobert_embeddings_path, 'rb') as f:
                biobert_embeddings = pickle.load(f)
        for ncbi_id in biobert_embeddings:
            if not isinstance(biobert_embeddings[ncbi_id], torch.Tensor):
                biobert_embeddings[ncbi_id] = torch.tensor(biobert_embeddings[ncbi_id])
    except Exception as e:
        print(f"Error loading BioBERT embeddings: {e}")
        raise
    
    print(f"Loading SciBERT embeddings from {scibert_embeddings_path}...")
    try:
        try:
            scibert_embeddings = torch.load(scibert_embeddings_path)
        except:
            with open(scibert_embeddings_path, 'rb') as f:
                scibert_embeddings = pickle.load(f)
        for ncbi_id in scibert_embeddings:
            if not isinstance(scibert_embeddings[ncbi_id], torch.Tensor):
                scibert_embeddings[ncbi_id] = torch.tensor(scibert_embeddings[ncbi_id])
    except Exception as e:
        print(f"Error loading SciBERT embeddings: {e}")
        raise
    
    # 融合embeddings
    fused_embeddings = {}
    for ncbi_id in biobert_embeddings:
        if ncbi_id in scibert_embeddings:
            if embedding_fusion == "mean":
                fused = (biobert_embeddings[ncbi_id] + scibert_embeddings[ncbi_id]) / 2
            elif embedding_fusion == "concat":
                fused = torch.cat([biobert_embeddings[ncbi_id], scibert_embeddings[ncbi_id]], dim=0)
            fused_embeddings[ncbi_id] = fused
    
    print(f"Fused embeddings for {len(fused_embeddings)} species")
    
    # 加载物种名称映射
    species_mapping_path = "species_mapping.json"
    ncbi_id_to_species = {}
    if os.path.exists(species_mapping_path):
        with open(species_mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
            ncbi_id_to_species = mapping.get("ncbi_id_to_species", {})
    
    train_dict, val_dict, test_dict = {}, {}, {}
    total_train, total_val, total_test = 0, 0, 0

    for cls, seqs in class_seq_dict.items():
        seqs = seqs.copy()
        random.shuffle(seqs)
        n = len(seqs)
        
        if n < 40:
            continue

        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        n_train = n - n_val - n_test

        if min_species_samples > 0 and n < min_species_samples:
            continue
        
        if n_val < min_samples or n_test < min_samples or n_train < min_samples:
            continue
        
        train_dict[cls] = seqs[:n_train]
        val_dict[cls] = seqs[n_train : n_train + n_val]
        test_dict[cls] = seqs[n_train + n_val :]
        
        total_train += n_train
        total_val += n_val
        total_test += n_test

    print(f"Total Train Samples: {total_train}")
    print(f"Total Val Samples: {total_val}")
    print(f"Total Test Samples: {total_test}")

    return train_dict, val_dict, test_dict, total_train, fused_embeddings


def generator_fn(rank, world_size, class_seq_dict, N, K, max_batches):
    """数据生成器（用于IterableDataset）"""
    batches_per_rank = max_batches // world_size
    remainder = max_batches % world_size
    if rank < remainder:
        batches_per_rank += 1

    all_sequences = []
    for cls, seqs in class_seq_dict.items():
        for seq in seqs:
            all_sequences.append({"seq": seq, "species": cls})
    
    random.shuffle(all_sequences)
    batch_size = N * K
    total_samples_needed = batches_per_rank * batch_size
    
    if len(all_sequences) < total_samples_needed:
        for i in range(total_samples_needed):
            yield random.choice(all_sequences)
    else:
        for i in range(total_samples_needed):
            yield all_sequences[i]


def encode_string(example, tokenizer, max_length):
    """将序列字符串tokenize"""
    encodings = tokenizer(
        example['seq'],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_special_tokens_mask=True
    )
    encodings['token_type_ids'] = [0] * max_length
    encodings['species'] = example['species']
    return encodings