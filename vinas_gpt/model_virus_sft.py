"""
Modified GPT model for SFT training with averaged species embeddings.
This model loads pretrained weights and creates a new species embedding 
by averaging all existing species embeddings.
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    species_vocab_size: int = 14192 # Updated to include special species token
    use_species_embeddings: bool = True # whether to use species embeddings or not

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        if config.use_species_embeddings:
            self.species_embedding = nn.Embedding(config.species_vocab_size, config.n_embd)

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, species_ids=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        
        if self.config.use_species_embeddings and species_ids is not None:# add species embeddings if applicable
            species_emb = self.species_embedding(species_ids)  # (B, T, D)
            tok_emb = tok_emb + species_emb
            
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    def expand_block_size(self, new_block_size):
        """
        Expand the block size using interpolation for position embeddings
        """
        old_block_size = self.config.block_size
        if new_block_size <= old_block_size:
            print(f"New block size {new_block_size} <= current {old_block_size}, no expansion needed")
            return
        
        print(f"Expanding block size from {old_block_size} to {new_block_size}")
        
        # Interpolate position embeddings
        old_pos_emb = self.transformer.wpe.weight.data  # [old_block_size, n_embd]
        
        # Create new position embedding with interpolation
        import torch.nn.functional as F
        # Reshape for interpolation: [1, n_embd, old_block_size]
        old_pos_emb_reshaped = old_pos_emb.transpose(0, 1).unsqueeze(0)
        # Interpolate to new size: [1, n_embd, new_block_size]
        new_pos_emb_reshaped = F.interpolate(
            old_pos_emb_reshaped, 
            size=new_block_size, 
            mode='linear', 
            align_corners=False
        )
        # Reshape back: [new_block_size, n_embd]
        new_pos_emb = new_pos_emb_reshaped.squeeze(0).transpose(0, 1)
        
        # Create new position embedding layer
        new_wpe = nn.Embedding(new_block_size, self.config.n_embd)
        new_wpe.weight.data = new_pos_emb
        self.transformer.wpe = new_wpe
        
        # Update attention bias if it exists
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                # Create new causal mask
                new_bias = torch.tril(torch.ones(new_block_size, new_block_size)).view(1, 1, new_block_size, new_block_size)
                block.attn.register_buffer("bias", new_bias)
        
        # Update config
        self.config.block_size = new_block_size
        print(f"Successfully expanded block size to {new_block_size}")

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, species_ids=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            species_cond = species_ids if species_ids is None or species_ids.size(1) <= self.config.block_size else species_ids[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond, species_ids=species_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            # extend species_ids if provided
            if species_ids is not None:
                species_next = torch.full_like(idx_next, species_ids[0, -1])  # Use the same species ID
                species_ids = torch.cat((species_ids, species_next), dim=1)

        return idx

    @classmethod
    def load_pretrained_for_sft(cls, pretrained_path, sft_config):
        """
        Load pretrained model and adapt for SFT with averaged species embeddings
        """
        print(f"Loading pretrained model from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        # Get pretrained model args
        pretrained_args = checkpoint['model_args']
        print(f"Pretrained model args: {pretrained_args}")
        if sft_config['vocab_size'] != pretrained_args['vocab_size']:
            raise ValueError(
                "SFT must retain the pre-training codon vocabulary: "
                f"dataset vocab_size={sft_config['vocab_size']}, "
                f"checkpoint vocab_size={pretrained_args['vocab_size']}."
            )
        
        # Create new config for SFT
        config = GPTConfig(
            block_size=sft_config.get('block_size', pretrained_args['block_size']),
            vocab_size=sft_config['vocab_size'],
            n_layer=pretrained_args['n_layer'],
            n_head=pretrained_args['n_head'],
            n_embd=pretrained_args['n_embd'],
            dropout=sft_config.get('dropout', 0.1),
            bias=pretrained_args['bias'],
            species_vocab_size=sft_config['species_vocab_size'],
            use_species_embeddings=True
        )
        
        # Create new model
        model = cls(config)
        
        # Load pretrained state dict
        pretrained_state = checkpoint['model']
        model_state = model.state_dict()
        
        # Remove wrappers introduced by torch.compile or DDP.
        cleaned_pretrained_state = {}
        for key, value in pretrained_state.items():
            cleaned_key = key
            for prefix in ('module.', '_orig_mod.'):
                if cleaned_key.startswith(prefix):
                    cleaned_key = cleaned_key[len(prefix):]
            cleaned_pretrained_state[cleaned_key] = value
        
        # Track loaded parameters
        loaded_params = 0
        total_params = 0
        
        # Load compatible parameters
        for name, param in model_state.items():
            total_params += param.numel()
            if name in cleaned_pretrained_state:
                if name == 'species_embedding.weight':
                    # Handle species embedding specially
                    pretrained_species_emb = cleaned_pretrained_state[name]  # Shape: [14191, n_embd]
                    special_species_id = pretrained_species_emb.size(0)
                    if config.species_vocab_size != special_species_id + 1:
                        raise ValueError(
                            "SFT species vocabulary must contain exactly one additional entry "
                            f"for the unannotated condition: got {config.species_vocab_size}, "
                            f"expected {special_species_id + 1}."
                        )
                    
                    # Average all pretrained species embeddings to create new embedding
                    avg_embedding = pretrained_species_emb.mean(dim=0, keepdim=True)  # Shape: [1, n_embd]
                    
                    # Initialize new species embedding
                    new_species_emb = torch.zeros(config.species_vocab_size, config.n_embd)
                    # Copy all original embeddings
                    new_species_emb[:pretrained_species_emb.size(0)] = pretrained_species_emb
                    # Set the new special species embedding as the average
                    new_species_emb[special_species_id] = avg_embedding.squeeze(0)
                    
                    model_state[name].copy_(new_species_emb)
                    loaded_params += param.numel()
                    print(f"Created averaged species embedding for special species ID {special_species_id}")
                elif param.shape == cleaned_pretrained_state[name].shape:
                    model_state[name].copy_(cleaned_pretrained_state[name])
                    loaded_params += param.numel()
                else:
                    print(f"Shape mismatch for {name}: model {param.shape} vs pretrained {cleaned_pretrained_state[name].shape}")
            else:
                print(f"Parameter {name} not found in pretrained model")
        
        print(f"Loaded {loaded_params:,} / {total_params:,} parameters ({loaded_params/total_params*100:.1f}%)")
        
        return model

if __name__ == "__main__":
    # Test loading pretrained model for SFT
    sft_config = {
        'vocab_size': 69,
        'species_vocab_size': 14192,
        'block_size': 512,
        'dropout': 0.1
    }
    
    try:
        model = GPT.load_pretrained_for_sft('model_ckpt/GPTvirus_ckpt.pt', sft_config)
        print("Successfully loaded pretrained model for SFT!")
        
        # Test forward pass
        batch_size = 2
        seq_len = 16
        idx = torch.randint(0, 69, (batch_size, seq_len))
        species_ids = torch.full((batch_size, seq_len), 14191)  # Special species ID
        
        logits, loss = model(idx, targets=idx, species_ids=species_ids)
        print(f"Forward pass successful! Logits shape: {logits.shape}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
