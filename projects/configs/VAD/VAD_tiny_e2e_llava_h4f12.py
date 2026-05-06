"""LLaVA + doScenes h4f12 config.

Inherits from `VAD_tiny_e2e.py` (single-source-of-truth for the base VAD
architecture) and layers on:
  * The LLaVA branch (model.type='VADLLaVA' + LLaVA wrapping params)
  * h4f12 dataset (4 history + 12 future steps from
    `vad_nuscenes_h4f12_*.pkl`)
  * doScenes natural-language instructions injected via
    `LoadDoScenesInstruction`. These flow through `img_metas['ego_instruction']`
    into `VADLLaVA._build_joint_drive_qa_text` and prepend
    `Driver intent: "<inst>"` to the LLaVA prompt.
"""
_base_ = ['./VAD_tiny_e2e.py']

# --- doScenes spec ---
fut_ts = 12
his_ts = 4

batch_size = 12   # RTX PRO 6000 (97 GB) — bs=12 reproduces the upstream b12 setting

# --- driveLM QA toggles (kept off by default for doScenes-only training) ---
drive_qa = False
drive_qa_mode = 'drivelm_subset'
drive_qa_samples_per_category = 1
llava_use_image = False
drive_qa_train_ann_file = 'data/nuscenes/nuscenes_driveqa_train.jsonl'
drive_qa_val_ann_file = 'data/nuscenes/nuscenes_driveqa_val.jsonl'
drive_qa_subset_file = 'data/nuscenes/v1_0_train_nus.json'

point_cloud_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

# --- driveLM mosaic transform (passthrough; off when drive_qa=False) ---
drive_qa_mosaic_transform = dict(
    type='PrepareDriveQAMosaic',
    enabled=drive_qa,
    include_image=llava_use_image,
    sample_num_per_category=drive_qa_samples_per_category,
    sample_categories=('Perception', 'Prediction'),
    tile_size=224,
    camera_order=(
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
        'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT',
    ),
)

# --- doScenes instruction transforms (random for train, deterministic for val/test) ---
load_doscenes_instruction_train = dict(
    type='LoadDoScenesInstruction',
    ann_dir='third_party/doScenes/Annotations',
    scene_token_to_name_json='data/nuscenes/scene_token_to_name.json',
    mode='random',
)
load_doscenes_instruction_test = dict(
    type='LoadDoScenesInstruction',
    ann_dir='third_party/doScenes/Annotations',
    scene_token_to_name_json='data/nuscenes/scene_token_to_name.json',
    mode='first',
)

doscenes_meta_keys = (
    'filename', 'ori_shape', 'img_shape', 'lidar2img', 'depth2img', 'cam2img',
    'pad_shape', 'scale_factor', 'flip', 'pcd_horizontal_flip',
    'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d', 'img_norm_cfg',
    'pcd_trans', 'sample_idx', 'prev_idx', 'next_idx', 'pcd_scale_factor',
    'pcd_rotation', 'pts_filename', 'transformation_3d_flow',
    'scene_token', 'can_bus',
    'ego_instruction', 'ego_instruction_type', 'ego_instruction_present',
    'has_static_reference', 'has_dynamic_reference',
)

# --- Pipelines (LLaVA mosaic + doScenes instruction injection) ---
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    load_doscenes_instruction_train,
    dict(type='CustomObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='CustomObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.4]),
    dict(type='PadMultiViewImage', size_divisor=32),
    drive_qa_mosaic_transform,
    dict(type='CustomDefaultFormatBundle3D', class_names=class_names, with_ego=True),
    dict(
        type='CustomCollect3D',
        meta_keys=doscenes_meta_keys,
        optional_keys=['llava_mosaic_img', 'drive_qa_samples'],
        keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'ego_his_trajs',
              'ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd', 'ego_lcf_feat',
              'gt_attr_labels', 'llava_mosaic_img', 'drive_qa_samples'],
    ),
]

file_client_args = dict(backend='disk')
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5,
         file_client_args=file_client_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    load_doscenes_instruction_test,
    dict(type='CustomObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='CustomObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='RandomScaleImageMultiViewImage', scales=[0.4]),
            dict(type='PadMultiViewImage', size_divisor=32),
            drive_qa_mosaic_transform,
            dict(type='CustomDefaultFormatBundle3D', class_names=class_names, with_label=False, with_ego=True),
            dict(
                type='CustomCollect3D',
                meta_keys=doscenes_meta_keys,
                optional_keys=['llava_mosaic_img', 'drive_qa_samples'],
                keys=['points', 'gt_bboxes_3d', 'gt_labels_3d', 'img',
                      'fut_valid_flag', 'ego_his_trajs', 'ego_fut_trajs',
                      'ego_fut_masks', 'ego_fut_cmd', 'ego_lcf_feat',
                      'gt_attr_labels', 'llava_mosaic_img', 'drive_qa_samples'],
            ),
        ],
    ),
]

# --- Model: switch to VADLLaVA wrapper, h4f12 head, default LoRA setup ---
model = dict(
    type='VADLLaVA',
    drive_qa=drive_qa,
    llava_use_image=llava_use_image,
    llava_enabled=True,
    llava_model_name='llava-hf/llava-1.5-7b-hf',
    llava_device='cuda',
    llava_dtype='float16',
    llava_replace_ego_fut_preds=False,
    llava_freeze=True,
    llava_use_planning_adapter=True,
    llava_use_projector=False,
    llava_adapter_query_tokens=8,
    llava_adapter_num_layers=2,
    llava_adapter_num_heads=8,
    llava_adapter_dropout=0.0,
    llava_adapter_internal_dim=768,
    llava_use_lora=True,
    llava_hidden_size_hint=4096,
    llava_retry_init=False,
    llava_gradient_checkpointing=False,  # 97 GB GPU — drop ckpt for ~30% speedup
    llava_checkpoint_mode='no_llava_base',
    llava_use_plan_constraint_loss=True,
    llava_plan_loss_weight=1.0,
    llava_qa_loss_weight=0.2,
    llava_text_max_length=256,  # extra room for "Driver intent: ..." prefix
    llava_image_pool_stride=2,
    llava_lora_r=16,
    llava_lora_alpha=32,
    llava_lora_dropout=0.05,
    llava_lora_target_modules=['q_proj', 'v_proj'],
    pts_bbox_head=dict(
        fut_ts=fut_ts,
        valid_fut_ts=fut_ts,
        # Phase 3 plan: bump motion-forecasting loss to reflect ECCV 2024
        # finding that dynamic representations are critical for interaction
        # scenarios (which is most of doScenes).
        loss_traj=dict(type='L1Loss', loss_weight=0.3),
    ),
)

# --- Data: h4f12 pkls + override pipelines ---
data_root = 'data/nuscenes/'
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=16,
    train=dict(
        ann_file=data_root + 'vad_nuscenes_h4f12_infos_temporal_train.pkl',
        fut_ts=fut_ts,
        drive_qa=drive_qa,
        drive_qa_mode=drive_qa_mode,
        drive_qa_ann_file=drive_qa_train_ann_file,
        drive_qa_subset_file=drive_qa_subset_file,
        pipeline=train_pipeline,
    ),
    val=dict(
        ann_file=data_root + 'vad_nuscenes_h4f12_infos_temporal_val.pkl',
        fut_ts=fut_ts,
        drive_qa=drive_qa,
        drive_qa_mode='normal',
        drive_qa_ann_file=drive_qa_val_ann_file,
        pipeline=test_pipeline,
    ),
    test=dict(
        ann_file=data_root + 'vad_nuscenes_h4f12_infos_temporal_val.pkl',
        fut_ts=fut_ts,
        drive_qa=drive_qa,
        drive_qa_mode='normal',
        drive_qa_ann_file=drive_qa_val_ann_file,
        pipeline=test_pipeline,
    ),
)

# Initialize from the official VAD pretrained checkpoint (60-epoch nuScenes).
# We do NOT load any internal/intermediate LoRA-fine-tuned ckpt; LoRA, the
# planning adapter, and both plan heads are trained from scratch on doScenes
# data so the paper can describe a single, clean fine-tune stage.
load_from = 'ckpts/VAD_tiny_e2e.pth'
resume_from = None

find_unused_parameters = True
fp16 = dict(loss_scale='dynamic')
optimizer_config = dict(grad_clip=dict(max_norm=2, norm_type=2))

# Fine-tune length: 30 epoch — full schedule for LoRA + adapter to fully
# converge from scratch.
total_epochs = 30
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
checkpoint_config = dict(interval=1, max_keep_ckpts=total_epochs)
evaluation = dict(interval=total_epochs, pipeline=test_pipeline, metric='bbox', map_metric='chamfer')
log_config = dict(interval=50)
optimizer = dict(
    type='AdamW',
    lr=4e-4,   # bs=12 → ~4× of bs=1's 1e-4 (linear-ish for stable AdamW)
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={
            'lora_': dict(lr_mult=0.1),
            '_planning_adapters': dict(lr_mult=0.2),
            '_llava_plan_head': dict(lr_mult=0.2),
        }
    ),
)
