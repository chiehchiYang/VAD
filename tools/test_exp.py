# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import sys
sys.path.append('')
import numpy as np
import argparse
import mmcv
import os
import copy
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import warnings
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
# from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test
from projects.mmdet3d_plugin.VAD.apis.test import custom_multi_gpu_test
from mmdet.datasets import replace_ImageToTensor
import time
import os.path as osp
import json

import warnings
warnings.filterwarnings("ignore")


def _eager_init_llava_before_load_checkpoint(model):
    """Initialize lazy LLaVA/LoRA modules before loading checkpoint."""
    lazy_init_fn = getattr(model, '_lazy_init_llava', None)
    if lazy_init_fn is None:
        return
    try:
        inited = bool(lazy_init_fn())
    except Exception as exc:
        warnings.warn(f'Pre-checkpoint llava eager init failed: {exc}')
        return
    if not inited:
        runtime_error = getattr(model, '_llava_runtime_error', None)
        warnings.warn(
            f'LLaVA eager init before checkpoint returned False. '
            f'runtime_error={runtime_error}'
        )


def _save_test_run_metadata(cfg, args, jsonfile_prefix):
    """Save config and checkpoint metadata alongside formatted test results."""
    mmcv.mkdir_or_exist(jsonfile_prefix)

    dumped_config_path = osp.join(jsonfile_prefix, osp.basename(args.config))
    cfg.dump(dumped_config_path)

    metadata_path = osp.join(jsonfile_prefix, 'test_run_info.json')
    metadata = {
        'config_path': osp.abspath(args.config),
        'dumped_config_path': osp.abspath(dumped_config_path),
        'checkpoint_path': osp.abspath(args.checkpoint),
        'resolved_checkpoint_path': osp.realpath(args.checkpoint),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
        'eval': args.eval,
        'cfg_options': args.cfg_options,
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def _to_serializable(value):
    """Convert numpy / tensor values to json-serializable Python values."""
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _extract_planning_metric_records(results, dataset):
    """Collect per-sample planning metrics together with sample identifiers."""
    records = []
    data_infos = getattr(dataset, 'data_infos', None)

    for sample_idx, res in enumerate(results):
        metric_results = res.get('metric_results', None)
        if metric_results is None:
            continue

        sample_info = {}
        if data_infos is not None and sample_idx < len(data_infos):
            sample_info = data_infos[sample_idx]

        record = {
            'sample_idx': sample_idx,
            'sample_token': sample_info.get('token'),
            'scene_token': sample_info.get('scene_token'),
            'frame_idx': sample_info.get('frame_idx'),
            'timestamp': sample_info.get('timestamp'),
            'prev_idx': sample_info.get('prev'),
            'next_idx': sample_info.get('next'),
        }
        for key, value in metric_results.items():
            record[key] = _to_serializable(value)
        records.append(record)

    return records


def _save_frame_idx_stats(records, out_dir):
    """Save simple frame index statistics for planning records."""
    valid_records = [
        record for record in records if bool(record.get('fut_valid_flag', False))
    ]

    frame_idx_counts = {}
    for record in valid_records:
        frame_idx = record.get('frame_idx')
        key = 'None' if frame_idx is None else str(frame_idx)
        frame_idx_counts[key] = frame_idx_counts.get(key, 0) + 1

    stats = {
        'num_records': len(records),
        'num_valid_records': len(valid_records),
        'num_frame_idx_0': sum(1 for record in valid_records if record.get('frame_idx') == 0),
        'num_frame_idx_ge_1': sum(
            1 for record in valid_records
            if record.get('frame_idx') is not None and record.get('frame_idx') >= 1),
        'frame_idx_counts': frame_idx_counts,
    }

    stats_path = osp.join(out_dir, 'planning_frame_idx_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f'saved planning frame index stats to {stats_path}')


def _rank_topk(records, metric_name, topk):
    ranked = sorted(
        records,
        key=lambda item: float(item.get(metric_name, float('-inf'))),
        reverse=True)
    return ranked[:topk]


def _save_ranked_records(records, metric_name, topk, out_path, title):
    top_records = _rank_topk(records, metric_name, topk)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(top_records, f, ensure_ascii=False, indent=2)

    print(f'\n{title}:')
    for rank, item in enumerate(top_records, start=1):
        print(
            f'[{rank}] sample_idx={item["sample_idx"]}, '
            f'sample_token={item.get("sample_token")}, '
            f'scene_token={item.get("scene_token")}, '
            f'frame_idx={item.get("frame_idx")}, '
            f'{metric_name}={item.get(metric_name)}'
        )
    print(f'saved ranked planning samples to {out_path}')


def _save_planning_topk(records, out_dir, topk):
    """Save per-sample planning metrics and top-k L2 samples."""
    mmcv.mkdir_or_exist(out_dir)

    all_metric_path = osp.join(out_dir, 'planning_metrics_per_sample.json')
    with open(all_metric_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f'saved planning metrics per sample to {all_metric_path}')
    _save_frame_idx_stats(records, out_dir)

    valid_records = [
        record for record in records if bool(record.get('fut_valid_flag', False))
    ]
    warm_records = [
        record for record in valid_records
        if record.get('frame_idx') is not None and record.get('frame_idx') >= 1
    ]
    horizons = ['plan_L2_1s', 'plan_L2_2s', 'plan_L2_3s']
    for metric_name in horizons:
        top_path = osp.join(out_dir, f'topk_{metric_name}.json')
        _save_ranked_records(
            valid_records,
            metric_name,
            topk,
            top_path,
            f'Top {min(topk, len(valid_records))} samples by {metric_name}')

        warm_top_path = osp.join(out_dir, f'topk_{metric_name}_frame_idx_ge_1.json')
        _save_ranked_records(
            warm_records,
            metric_name,
            topk,
            warm_top_path,
            f'Top {min(topk, len(warm_records))} samples by {metric_name} with frame_idx >= 1')

        per_scene_records = {}
        for record in valid_records:
            scene_token = record.get('scene_token')
            if scene_token is None:
                continue
            best_record = per_scene_records.get(scene_token)
            if best_record is None or float(record.get(metric_name, float('-inf'))) > float(
                    best_record.get(metric_name, float('-inf'))):
                per_scene_records[scene_token] = record

        scene_top_path = osp.join(out_dir, f'topk_{metric_name}_per_scene_top1.json')
        _save_ranked_records(
            list(per_scene_records.values()),
            metric_name,
            topk,
            scene_top_path,
            f'Top {min(topk, len(per_scene_records))} scenes by worst {metric_name}')


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--json_dir', help='json parent dir name file') # NOTE: json file parent folder name
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--planning-topk',
        type=int,
        default=10,
        help='number of top planning L2 samples to dump for each horizon')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    _eager_init_llava_before_load_checkpoint(model)
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir,
                                        args.gpu_collect)

    tmp = {}
    tmp['bbox_results'] = outputs
    outputs = tmp
    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            if isinstance(outputs, list):
                mmcv.dump(outputs, args.out)
            else:
                mmcv.dump(outputs['bbox_results'], args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        kwargs['jsonfile_prefix'] = osp.join(
            'test',
            args.config.split('/')[-1].split('.')[-2],
            time.ctime().replace(' ', '_').replace(':', '_'))
        _save_test_run_metadata(cfg, args, kwargs['jsonfile_prefix'])
        print(f'\nsaved test metadata to {kwargs["jsonfile_prefix"]}')

        planning_records = _extract_planning_metric_records(
            outputs['bbox_results'], dataset)
        _save_planning_topk(
            planning_records, kwargs['jsonfile_prefix'], args.planning_topk)

        if args.format_only:
            dataset.format_results(outputs['bbox_results'], **kwargs)

        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))

            print(dataset.evaluate(outputs['bbox_results'], **eval_kwargs))


if __name__ == '__main__':
    main()
