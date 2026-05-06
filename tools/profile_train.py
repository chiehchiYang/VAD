"""Profile a few VAD training iterations with torch.profiler.

Outputs:
- chrome trace at ./tmp_profile/trace_*.json (open in chrome://tracing or perfetto)
- top-N op tables (cuda + cpu) printed to stdout
"""
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import build_optimizer, load_checkpoint  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

import projects.mmdet3d_plugin  # noqa: F401,E402  (registers VAD)
from projects.mmdet3d_plugin.datasets.builder import build_dataloader  # noqa: E402


CFG = 'projects/configs/VAD/VAD_tiny_e2e_llava.py'
CKPT = 'output_llava_v2/epoch_18.pth'  # set to None to skip
OUT_DIR = './tmp_profile'
WARMUP_ITERS = 3
PROFILE_ACTIVE = 7
SAMPLES_PER_GPU = 12
WORKERS_PER_GPU = 16


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print('==> Loading config')
    cfg = Config.fromfile(CFG)
    cfg.data.samples_per_gpu = SAMPLES_PER_GPU
    cfg.data.workers_per_gpu = WORKERS_PER_GPU
    cfg.model.llava_enabled = True
    cfg.work_dir = OUT_DIR

    print('==> Building dataset')
    t0 = time.time()
    dataset = build_dataset(cfg.data.train)
    print(f'   dataset built in {time.time() - t0:.1f}s, len={len(dataset)}')

    print('==> Building dataloader')
    loader = build_dataloader(
        dataset,
        SAMPLES_PER_GPU,
        WORKERS_PER_GPU,
        num_gpus=1,
        dist=False,
        seed=0,
        shuffler_sampler=cfg.data.shuffler_sampler,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    print('==> Building model')
    t0 = time.time()
    model = build_detector(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'),
    )
    model.init_weights()
    print(f'   model built in {time.time() - t0:.1f}s')

    if CKPT and os.path.exists(CKPT):
        print(f'==> Loading checkpoint {CKPT}')
        load_checkpoint(model, CKPT, map_location='cpu', strict=False)

    model.cuda()
    model.train()
    optimizer = build_optimizer(model, cfg.optimizer)

    model = MMDataParallel(model, device_ids=[0])

    grad_clip_cfg = cfg.optimizer_config.get('grad_clip')

    def step(data):
        outputs = model.train_step(data, optimizer)
        loss = outputs['loss']
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_cfg is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip_cfg['max_norm'],
                norm_type=grad_clip_cfg['norm_type'],
            )
        optimizer.step()
        return outputs

    data_iter = iter(loader)

    print(f'\n==> Warmup {WARMUP_ITERS} iters')
    for i in range(WARMUP_ITERS):
        t0 = time.time()
        td0 = time.time()
        data = next(data_iter)
        td = time.time() - td0
        out = step(data)
        torch.cuda.synchronize()
        print(f'   warmup {i}: total={time.time()-t0:.2f}s '
              f'data={td:.2f}s loss={out["loss"].item():.3f}')

    print(f'\n==> Profile {PROFILE_ACTIVE} iters')
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    prof = torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=0, warmup=1, active=PROFILE_ACTIVE, repeat=1
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(OUT_DIR),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
    )
    with prof:
        for i in range(1 + PROFILE_ACTIVE):
            t0 = time.time()
            td0 = time.time()
            data = next(data_iter)
            td = time.time() - td0
            out = step(data)
            torch.cuda.synchronize()
            prof.step()
            print(f'   prof  {i}: total={time.time()-t0:.2f}s '
                  f'data={td:.2f}s loss={out["loss"].item():.3f}')

    print('\n========== Top 40 ops by CUDA time ==========')
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=40))

    print('\n========== Top 25 ops by CPU time ==========')
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=25))

    print('\n==> Trace files (open in chrome://tracing or ui.perfetto.dev):')
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith('.pt.trace.json') or f.endswith('.json'):
            print(f'   {os.path.join(OUT_DIR, f)}')


if __name__ == '__main__':
    main()
