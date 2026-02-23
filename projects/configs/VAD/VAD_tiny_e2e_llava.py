_base_ = ['./VAD_tiny_e2e.py']

plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
cudnn_benchmark = True

# Use VADLLaVA wrapper while keeping the original VAD_tiny_e2e settings.
model = dict(
    type='VADLLaVA',
    llava_enabled=True,
    llava_model_name='llava-hf/llava-1.5-7b-hf',
    llava_device='cuda',
    llava_dtype='float16',
    llava_max_new_tokens=128,
    llava_replace_ego_fut_preds=False,
    llava_freeze=True,
    llava_use_planning_adapter=True,
    llava_use_projector=False,
    llava_adapter_query_tokens=8,
    llava_adapter_num_layers=2,
    llava_adapter_num_heads=8,
    llava_adapter_dropout=0.0,
    llava_adapter_internal_dim=768,
    llava_use_lora=False,
    llava_hidden_size_hint=4096,
    llava_retry_init=False,
    llava_strict_freeze=True,
    llava_no_grad_forward=True,
    llava_checkpoint_mode='no_llava_base',
    llava_lora_r=8,
    llava_lora_alpha=16,
    llava_lora_dropout=0.05,
    llava_lora_target_modules=[
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'up_proj', 'down_proj', 'gate_proj',
    ],
)

# Load pretrained VAD weights.
# Replace with your checkpoint path, e.g. ckpts/VAD_tiny_e2e_epoch_60.pth
load_from = 'ckpts/VAD_tiny_e2e.pth'
resume_from = None

# DDP: this model has conditional branches / lazy modules.
find_unused_parameters = True

# Enable mixed precision to reduce activation memory.
fp16 = dict(loss_scale='dynamic')

total_epochs = 30
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
