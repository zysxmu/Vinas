"""
模型定义：BertWithSpeciesEmbedding 和 BlockAttentionResidualModule
"""
import torch
import torch.nn as nn
from transformers import BertForMaskedLM, BertConfig
from transformers.modeling_outputs import ModelOutput


class BlockAttentionResidualModule(torch.nn.Module):
    """
    块注意力残差模块
    只在块之间使用注意力，块内使用标准残差
    """
    def __init__(self, hidden_size=768, num_heads=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        self.query_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.key_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.value_proj = torch.nn.Linear(hidden_size, hidden_size)
        
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.out_proj = torch.nn.Linear(hidden_size, hidden_size)
        self.gate = torch.nn.Parameter(torch.tensor(0.1))
    
    def forward(self, current_block_output, history_block_outputs):
        if history_block_outputs is None or len(history_block_outputs) == 0:
            return current_block_output
        
        batch_size = current_block_output.size(0)
        seq_len = current_block_output.size(1)
        
        current_cls = current_block_output[:, 0, :]
        history_cls_list = [h[:, 0, :] for h in history_block_outputs]
        history_cls = torch.stack(history_cls_list, dim=1)
        
        query = self.query_proj(current_cls).unsqueeze(1)
        keys = self.key_proj(history_cls)
        values = self.value_proj(history_cls)
        
        scores = torch.matmul(query, keys.transpose(-2, -1))
        scores = scores / (self.hidden_size ** 0.5)
        weights = torch.nn.functional.softmax(scores, dim=-1)
        
        weighted = torch.matmul(weights, values)
        weighted = weighted.squeeze(1)
        weighted = weighted.unsqueeze(1).expand(-1, seq_len, -1)
        
        output = self.out_proj(weighted)
        output = self.norm(output)
        
        return current_block_output + self.gate * output


class BertWithSpeciesEmbedding(BertForMaskedLM):
    def __init__(self, config, species_embedding_dim=768):
        super().__init__(config)
        self.species_embedding_proj = torch.nn.Linear(species_embedding_dim, config.hidden_size)
        self.block_attention = BlockAttentionResidualModule(config.hidden_size, num_heads=config.num_attention_heads)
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
        if inputs_embeds is None:
            inputs_embeds = self.bert.embeddings(input_ids, position_ids=position_ids, token_type_ids=token_type_ids)

        if species_embedding is not None:
            projected_species_embedding = self.species_embedding_proj(species_embedding)
            seq_len = inputs_embeds.shape[1]
            species_embedding_expanded = projected_species_embedding.unsqueeze(1).repeat(1, seq_len, 1)
            inputs_embeds = inputs_embeds + species_embedding_expanded

        if attention_mask is not None:
            extended_attention_mask = attention_mask[:, None, None, :]
            extended_attention_mask = extended_attention_mask.to(dtype=inputs_embeds.dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(inputs_embeds.dtype).min
        else:
            extended_attention_mask = None

        if head_mask is None:
            head_mask = [None] * self.config.num_hidden_layers

        hidden_states = inputs_embeds
        block_outputs = []
        layers = self.bert.encoder.layer
        
        for block_idx in range(self.num_blocks):
            start_idx = block_idx * self.layers_per_block
            end_idx = start_idx + self.layers_per_block
            
            for i in range(start_idx, end_idx):
                layer = layers[i]
                layer_output = layer(
                    hidden_states,
                    attention_mask=extended_attention_mask,
                    head_mask=head_mask[i],
                    output_attentions=False,
                )
                hidden_states = layer_output[0]
            
            block_outputs.append(hidden_states)
            
            if len(block_outputs) > 1:
                hidden_states = self.block_attention(hidden_states, block_outputs[:-1])

        sequence_output = hidden_states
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
            hidden_states=block_outputs,
            attentions=None
        )