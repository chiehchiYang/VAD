_base_ = ['./VAD_tiny_e2e.py']

plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
cudnn_benchmark = True

drive_qa = False
drive_qa_mode = 'drivelm_subset' # DRIVE_QA_MODES = ('normal', 'drivelm', 'drivelm_subset')
drive_qa_samples_per_category = 1
llava_use_image = False
drive_qa_train_ann_file = 'data/nuscenes/nuscenes_driveqa_train.jsonl'
drive_qa_val_ann_file = 'data/nuscenes/nuscenes_driveqa_val.jsonl'
drive_qa_subset_file = 'data/nuscenes/v1_0_train_nus.json'
point_cloud_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
voxel_size = [0.15, 0.15, 4]

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
num_classes = len(class_names)

batch_size = 1

drive_qa_mosaic_transform = dict(
    type='PrepareDriveQAMosaic',
    enabled=drive_qa,
    include_image=llava_use_image,
    sample_num_per_category=drive_qa_samples_per_category,
    sample_categories=('Perception', 'Prediction'),
    tile_size=224,
    camera_order=(
        'CAM_FRONT_LEFT',
        'CAM_FRONT',
        'CAM_FRONT_RIGHT',
        'CAM_BACK_LEFT',
        'CAM_BACK',
        'CAM_BACK_RIGHT',
    ),
)

# Use VADLLaVA wrapper while keeping the original VAD_tiny_e2e settings.
model = dict(
    type='VADLLaVA',
    drive_qa=drive_qa,
    llava_use_image=llava_use_image,
    llava_enabled=False,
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
    llava_gradient_checkpointing=True,
    llava_checkpoint_mode='no_llava_base',
    llava_use_plan_constraint_loss=True,
    llava_plan_loss_weight=1.0,
    llava_qa_loss_weight=0.2,
    llava_text_max_length=192,
    llava_image_pool_stride=2,
    llava_lora_r=16,
    llava_lora_alpha=32,
    llava_lora_dropout=0.05,
    # llava_lora_target_modules=[
    #     'q_proj', 'k_proj', 'v_proj', 'o_proj',
    #     'up_proj', 'down_proj', 'gate_proj',
    # ],
    llava_lora_target_modules=['q_proj', 'v_proj'],
)

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='CustomObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='CustomObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.4]),
    dict(type='PadMultiViewImage', size_divisor=32),
    drive_qa_mosaic_transform,
    dict(type='CustomDefaultFormatBundle3D', class_names=class_names, with_ego=True),
    dict(
        type='CustomCollect3D',
        optional_keys=['llava_mosaic_img', 'drive_qa_samples'],
        keys=[
            'gt_bboxes_3d', 'gt_labels_3d', 'img', 'ego_his_trajs',
            'ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd', 'ego_lcf_feat',
            'gt_attr_labels', 'llava_mosaic_img', 'drive_qa_samples'
        ],
    ),
]

file_client_args = dict(backend='disk')
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPointsFromFile',
         coord_type='LIDAR',
         load_dim=5,
         use_dim=5,
         file_client_args=file_client_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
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
                optional_keys=['llava_mosaic_img', 'drive_qa_samples'],
                keys=[
                    'points', 'gt_bboxes_3d', 'gt_labels_3d', 'img', 'fut_valid_flag',
                    'ego_his_trajs', 'ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd',
                    'ego_lcf_feat', 'gt_attr_labels', 'llava_mosaic_img', 'drive_qa_samples'
                ],
            ),
        ],
    ),
]

# Load pretrained VAD weights.
# Replace with your checkpoint path, e.g. ckpts/VAD_tiny_e2e_epoch_60.pth
load_from = 'ckpts/VAD_tiny_e2e.pth'
resume_from = None

# DDP: this model has conditional branches / lazy modules.
find_unused_parameters = True

# Enable mixed precision to reduce activation memory.
fp16 = dict(loss_scale='dynamic')
# fp16 = dict(loss_scale=128.)

optimizer_config = dict(grad_clip=dict(max_norm=2, norm_type=2))

total_epochs = 30
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)

optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={
            'lora_': dict(lr_mult=0.1),
            '_planning_adapters': dict(lr_mult=0.2),
            '_llava_plan_head': dict(lr_mult=0.2),
        }
    ),
)

data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=4, # --cfg-options data.workers_per_gpu=16 for faster inference
    train=dict(
        drive_qa=drive_qa,
        drive_qa_mode=drive_qa_mode,
        drive_qa_ann_file=drive_qa_train_ann_file,
        drive_qa_subset_file=drive_qa_subset_file,
        pipeline=train_pipeline,
    ),
    val=dict(
        drive_qa=drive_qa,
        drive_qa_mode='normal',
        drive_qa_ann_file=drive_qa_val_ann_file,
        pipeline=test_pipeline,
    ),
    test=dict(
        drive_qa=drive_qa,
        drive_qa_mode='normal',
        drive_qa_ann_file=drive_qa_val_ann_file,
        pipeline=test_pipeline,
    ),
)
