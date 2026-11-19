# Dataset and output paths can be overridden by scripts/run_sft.sh.
out_dir = 'model_ckpt/sft/mrna_mrl_sft'
pretrained_path = 'model_ckpt/pretrain/ckpt.pt'
dataset = 'mrna_mrl_sft'
init_from = 'pretrained'

wandb_log = True
wandb_project = 'gpt-virus-sft'
wandb_run_name = 'mrna-mrl-sft'

batch_size = 8
block_size = 1026
gradient_accumulation_steps = 8

max_iters = 100000
lr_decay_iters = 100000
warmup_iters = 1000
learning_rate = 1e-4
min_lr = 1e-5

eval_interval = 1000
eval_iters = 200
log_interval = 100
always_save_checkpoint = False

weight_decay = 0.01
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
