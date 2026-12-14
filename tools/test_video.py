"""Sequential video inference with global-feature state passing.

For each frame t, the global description of frame t-1 is passed to the model so
that temporal fusion can condition detection on it. After detecting frame t,
its own description becomes the state for the next frame.

Example::

    python tools/test_video.py \
        configs/video_retinanet/video_retinanet_r50_fpn.py \
        checkpoints/video_retinanet.pth \
        --frames-dir data/video/test/seq1 \
        --out results.pkl
"""

import argparse
import glob
import os

import mmcv
import torch
from mmcv.parallel import scatter

from mmdet.apis import init_detector
from mmdet.datasets.pipelines import Compose


def parse_args():
    parser = argparse.ArgumentParser(description='Sequential video detection')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--frames-dir', required=True,
                        help='directory of ordered frame images')
    parser.add_argument('--pattern', default='*.jpg', help='frame glob pattern')
    parser.add_argument('--out', default=None, help='output result pkl path')
    parser.add_argument('--device', default='cuda:0', help='device for inference')
    return parser.parse_args()


def build_single_frame_pipeline(cfg):
    """Build a plain single-frame inference pipeline (no TTA wrapper)."""
    transforms = [
        dict(type='LoadImageFromFile'),
        dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
        dict(type='Normalize',
             mean=[123.675, 116.28, 103.53],
             std=[58.395, 57.12, 57.375],
             to_rgb=True),
        dict(type='Pad', size_divisor=32),
        dict(type='ImageToTensor', keys=['img']),
        dict(type='Collect', keys=['img'],
             meta_keys=['filename', 'ori_filename', 'ori_shape', 'img_shape',
                        'pad_shape', 'scale_factor', 'flip', 'flip_direction',
                        'img_norm_cfg']),
    ]
    return Compose(transforms)


def main():
    args = parse_args()
    cfg = mmcv.Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    model = init_detector(cfg, args.checkpoint, device=args.device)
    model.eval()

    pipeline = build_single_frame_pipeline(cfg)
    frames = sorted(glob.glob(os.path.join(args.frames_dir, args.pattern)))
    if not frames:
        raise RuntimeError(
            f'No frames found in {args.frames_dir} with pattern {args.pattern}')

    results = []
    g_prev = None
    for idx, frame in enumerate(frames):
        data_sample = pipeline(dict(img_info=dict(filename=frame), img_prefix=None))
        data = scatter([data_sample], [0])[0]

        with torch.no_grad():
            if g_prev is None:
                det = model(return_loss=False, **data)
            else:
                det = model(return_loss=False, g_prev=g_prev, **data)
            if model.with_global_head:
                g_prev = model.get_global_feature(data['img'].data)

        results.append(det)
        n_det = sum(len(c) for c in det[0])
        print(f'[{idx + 1}/{len(frames)}] {os.path.basename(frame)}: '
              f'{n_det} detections')

    if args.out is not None:
        mmcv.dump(results, args.out)
        print(f'Saved results to {args.out}')


if __name__ == '__main__':
    main()
