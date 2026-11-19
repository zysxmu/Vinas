# Full GPTVirus pre-training configuration used by the server launch script.
out_dir = 'model_ckpt/pretrain'
dataset = 'virus-v3'
model_type = 'gpt2-medium'
n_layer = 24
n_head = 16
n_embd = 1024

wandb_log = True
wandb_project = 'virus-gpt2'
wandb_run_name = 'gptvirus-medium-pretrain'

batch_size = 6
block_size = 512
gradient_accumulation_steps = 40

max_iters = 600000
lr_decay_iters = 600000
warmup_iters = 2000
learning_rate = 6e-4
min_lr = 6e-5

eval_interval = 1000
eval_iters = 200
log_interval = 10
always_save_checkpoint = False

weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
