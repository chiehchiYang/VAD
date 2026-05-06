- VAD e2e training:
    command: 
    python -m torch.distributed.run --nproc_per_node=3 --master_port=2333 tools/train.py projects/configs/VAD/VAD_tiny_e2e.py --launcher pytorch --deterministic --work-dir ./tmp_vad
    misc:
        batch = 2, mem 10GB
    log:
    2026-02-24 18:18:25,504 - mmdet - INFO - Epoch [1][100/4689]    lr: 9.307e-05, eta: 6 days, 8:11:07, time: 1.948, data_time: 0.684, memory: 7803, loss_cls: 1.2730, loss_bbox: 1.4522, loss_traj: 0.6424, loss_traj_cls: 0.1222, loss_map_cls: 0.9628, loss_map_bbox: 0.0000, loss_map_iou: 0.0000, loss_map_pts: 4.5007, loss_map_dir: 0.0880, loss_plan_reg: 0.3097, loss_plan_bound: 0.0000, loss_plan_col: 0.0000, loss_plan_dir: 0.0000, d0.loss_cls: 1.3108, d0.loss_bbox: 1.4570, d1.loss_cls: 1.2819, d1.loss_bbox: 1.4522, d0.loss_map_cls: 0.9536, d0.loss_map_bbox: 0.0000, d0.loss_map_iou: 0.0000, d0.loss_map_pts: 4.7733, d0.loss_map_dir: 0.0890, d1.loss_map_cls: 0.9581, d1.loss_map_bbox: 0.0000, d1.loss_map_iou: 0.0000, d1.loss_map_pts: 4.5315, d1.loss_map_dir: 0.0879, loss: 26.2462, grad_norm: 16.7715

VAD e2e llava training:
    command: 
    python -m torch.distributed.run --nproc_per_node=3 --master_port=2333 tools/train.py projects/configs/VAD/VAD_tiny_e2e_llava.py --launcher pytorch --deterministic --work-dir ./output_llava_v2
    misc:
        batch = 2, mem 22~23GB

CUDA_VISIBLE_DEVICES=1 HF_TOKEN="$HF_TOKEN" python ./tools/generate_nusc_QA.py \
        --ann-file ./data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
        --output-jsonl ./data/nuscenes/nuscenes_driveqa_train_70b_1.jsonl \
        --start-idx 8000 \
        --end-idx 12000 \
        --resume \
        --print-every 10 \
        --max-agents 30 \
        --max-new-tokens 4096 \
        --num-retries 3 \
        --no-4bit 

# eval
CUDA_VISIBLE_DEVICES=4 python tools/test_exp.py projects/configs/VAD/VAD_tiny_e2e.py ./ckpts/VAD_tiny_e2e.pth --launcher none --eval bbox --tmpdir tmp --planning-topk 20

# visualization
python tools/analysis_tools/visualization.py --result-path ./test --save-path ./vis





# Train on RTX pro 6000


conda activate vad-llava-pro6000
cd /media/user/data1/chiehchi/VAD

export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 --master_port=2333 tools/train.py projects/configs/VAD/VAD_tiny_e2e_llava.py --launcher pytorch --deterministic --work-dir ./output_llava_v2



CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
    --nproc_per_node=2 --master_port=2333 \
    tools/train.py projects/configs/VAD/VAD_tiny_e2e_llava.py \
    --launcher pytorch --deterministic \
    --work-dir ./output_llava_v2 \
    --cfg-options data.samples_per_gpu=2



conda activate vad-llava-pro6000
export HF_HUB_OFFLINE=1
python tools/test_exp.py projects/configs/VAD/VAD_tiny_e2e_llava.py \
    output_llava_v2/latest.pth --launcher none --eval bbox --tmpdir tmp \
    --cfg-options model.llava_enabled=True