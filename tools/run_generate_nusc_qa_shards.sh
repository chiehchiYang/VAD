#!/usr/bin/env bash

set -euo pipefail
HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN env var before running}"
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "HF_TOKEN is not set." >&2
    exit 1
fi

shard_ids=(0 1 2 3 4 5)
start_indices=(0 1000 2000 3000 4000 5000)
end_indices=(1000 2000 3000 4000 5000 -1)

default_gpus=(2 3 4 5 6 7)
if [[ $# -eq 0 ]]; then
    gpu_devices=("${default_gpus[@]}")
else
    gpu_devices=("$@")
fi

if [[ ${#gpu_devices[@]} -ne ${#shard_ids[@]} ]]; then
    echo "Expected ${#shard_ids[@]} GPU ids, got ${#gpu_devices[@]}." >&2
    echo "Usage: HF_TOKEN=... $0 [gpu0 gpu1 gpu2 gpu3 gpu4 gpu5]" >&2
    exit 1
fi

pids=()
for idx in "${!shard_ids[@]}"; do
    shard_id="${shard_ids[$idx]}"
    cuda_device="${gpu_devices[$idx]}"
    start_idx="${start_indices[$idx]}"
    end_idx="${end_indices[$idx]}"
    output_jsonl="./data/nuscenes/nuscenes_driveqa_val_${shard_id}.jsonl"

    echo "[Shard ${shard_id}] cuda=${cuda_device} start_idx=${start_idx} end_idx=${end_idx}"

    CUDA_VISIBLE_DEVICES="${cuda_device}" HF_TOKEN="${HF_TOKEN}" python ./tools/generate_nusc_QA.py \
        --ann-file ./data/nuscenes/vad_nuscenes_infos_temporal_val.pkl \
        --output-jsonl "${output_jsonl}" \
        --start-idx "${start_idx}" \
        --end-idx "${end_idx}" \
        --resume \
        --print-every 10 \
        --max-agents 30 \
        --max-new-tokens 2200 \
        --num-retries 3 \
        --no-4bit &

    pids+=("$!")
done

for pid in "${pids[@]}"; do
    wait "${pid}"
done
