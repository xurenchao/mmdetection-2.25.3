# Copyright (c) OpenMMLab. All rights reserved.
"""Video frame-pair dataset.

The dataset reads a *manifest* that describes pairs of consecutive frames
``(t-1, t)``. Each manifest entry is a dict::

    {
        'prev': {'filename': 'seq1/0001.jpg', 'width': 1280, 'height': 720,
                 'ann': {'bboxes': ..., 'labels': ...}},   # frame t-1
        'cur':  {'filename': 'seq1/0002.jpg', 'width': 1280, 'height': 720,
                 'ann': {'bboxes': ..., 'labels': ...}}    # frame t
    }

For training, the annotation used for detection is that of the **current**
frame; the previous frame is only used as temporal context. Both frames go
through the same augmentation pipeline with a synchronized random seed so that
geometric / photometric transforms are consistent across the pair. The two
processed images are concatenated along the channel dimension into a single
``(6, H, W)`` tensor, which :class:`VideoRetinaNet` splits internally.

At inference time (``test_mode=True``) only the current frame is processed;
the caller is responsible for carrying the previous frame's global description
vector into :meth:`VideoRetinaNet.simple_test` via ``g_prev``.
"""

import copy
import os.path as osp
import random
import warnings

import mmcv
import numpy as np
import torch
from torch.utils.data import Dataset

from .builder import DATASETS
from .pipelines import Compose


@DATASETS.register_module()
class VideoFramePairDataset(Dataset):
    """Dataset yielding consecutive frame pairs for temporal detection.

    Args:
        ann_file (str): Path to the manifest file (loadable by ``mmcv.load``).
        pipeline (list[dict]): Processing pipeline applied to each frame.
        classes (str | Sequence[str] | None): Class names. If None,
            ``CLASSES`` is used.
        data_root (str | None): Root prepended to relative image paths.
        img_prefix (str): Prefix for image filenames.
        test_mode (bool): If True, only the current frame is returned.
        filter_empty_gt (bool): Reserved for API compatibility.
        file_client_args (dict): MMCV file client config.
    """

    CLASSES = None

    def __init__(self,
                 ann_file,
                 pipeline,
                 classes=None,
                 data_root=None,
                 img_prefix='',
                 test_mode=False,
                 filter_empty_gt=False,
                 file_client_args=dict(backend='disk')):
        self.ann_file = ann_file
        self.data_root = data_root
        self.img_prefix = img_prefix
        self.test_mode = test_mode
        self.filter_empty_gt = filter_empty_gt
        self.file_client = mmcv.FileClient(**file_client_args)
        self.CLASSES = self.get_classes(classes)

        if self.data_root is not None:
            if not osp.isabs(self.ann_file):
                self.ann_file = osp.join(self.data_root, self.ann_file)
            if self.img_prefix and not osp.isabs(self.img_prefix):
                self.img_prefix = osp.join(self.data_root, self.img_prefix)

        if hasattr(self.file_client, 'get_local_path'):
            with self.file_client.get_local_path(self.ann_file) as local_path:
                self.pairs = mmcv.load(local_path)
        else:
            warnings.warn('The used MMCV version does not have get_local_path. '
                          'Treating ann_file as a local path.')
            self.pairs = mmcv.load(self.ann_file)

        self.pipeline = Compose(pipeline)
        self.flag = np.zeros(len(self.pairs), dtype=np.uint8)

    def __len__(self):
        return len(self.pairs)

    @classmethod
    def get_classes(cls, classes=None):
        """Resolve class names from a file, list, or ``CLASSES``."""
        if classes is None:
            return cls.CLASSES
        if isinstance(classes, str):
            class_names = mmcv.list_from_file(classes)
        elif isinstance(classes, (tuple, list)):
            class_names = classes
        else:
            raise ValueError(f'Unsupported type {type(classes)} of classes.')
        return tuple(class_names)

    def get_cat_ids(self, idx):
        """Category ids of the current frame of a pair."""
        ann = self.pairs[idx]['cur'].get('ann', {})
        labels = ann.get('labels', [])
        return [int(x) for x in labels]

    def _pre_pipeline(self, results):
        results['img_prefix'] = self.img_prefix
        results['bbox_fields'] = []
        results['mask_fields'] = []
        results['seg_fields'] = []

    def _process_frame(self, frame_info, seed):
        """Run the pipeline on one frame with a fixed random seed."""
        # Python random
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            results = dict(img_info=copy.deepcopy(frame_info))
            ann = frame_info.get('ann')
            if ann is not None:
                results['ann_info'] = copy.deepcopy(ann)
            self._pre_pipeline(results)
            return self.pipeline(results)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def prepare_train(self, idx):
        pair = self.pairs[idx]
        seed = np.random.randint(0, 2**31 - 1)
        # Both frames share the same seed -> consistent augmentation.
        prev = self._process_frame(pair['prev'], seed)
        cur = self._process_frame(pair['cur'], seed)

        img_prev = prev['img'].data
        img_cur = cur['img'].data
        if img_prev.shape != img_cur.shape:
            raise ValueError(
                'Frame pair images must have the same shape after pipeline, '
                f'got {tuple(img_prev.shape)} and {tuple(img_cur.shape)}')
        # DefaultFormatBundle produces torch tensors (C, H, W). Store prev in
        # channels 0:3 and cur in 3:6; VideoRetinaNet views (N, 6, H, W) as
        # (N*2, 3, H, W), which interleaves to [prev0, cur0, prev1, cur1, ...],
        # then splits with [0::2] (prev) and [1::2] (cur).
        img = torch.cat([img_prev, img_cur], dim=0)

        # Detection is supervised on the current frame only, so only its meta
        # is needed by the bbox head.
        results = dict(
            img=img,
            img_meta=cur['img_meta'].data,
            gt_bboxes=cur['gt_bboxes'].data,
            gt_labels=cur['gt_labels'].data)
        if 'gt_bboxes_ignore' in cur:
            results['gt_bboxes_ignore'] = [cur['gt_bboxes_ignore'].data]
        return results

    def prepare_test(self, idx):
        pair = self.pairs[idx]
        cur = self._process_frame(pair['cur'], 0)
        results = dict(
            img=cur['img'].data,
            img_meta=cur['img_meta'].data)
        if 'gt_bboxes' in cur:
            results['gt_bboxes'] = cur['gt_bboxes'].data
            results['gt_labels'] = cur['gt_labels'].data
        return results

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test(idx)
        while True:
            try:
                return self.prepare_train(idx)
            except (KeyError, ValueError) as e:
                warnings.warn(f'Skipping pair {idx}: {e}')
                idx = (idx + 1) % len(self.pairs)
