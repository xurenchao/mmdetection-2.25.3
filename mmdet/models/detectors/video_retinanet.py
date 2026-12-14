# Copyright (c) OpenMMLab. All rights reserved.
"""Video detector with a global-description head and temporal fusion.

The detector keeps the canonical ``backbone + neck + bbox_head`` structure of
RetinaNet. It adds two extra pieces:

* ``global_head``: maps backbone features of a frame to a compact semantic
  description vector ``g`` of the whole image (auxiliary multi-label loss).
* ``temporal_fusion``: injects the previous frame's ``g`` into the current
  frame's backbone features, *before* the neck.

During training, each sample is a pair of consecutive frames ``(t-1, t)``.
The dataset stacks them along the channel dimension, so ``img`` has shape
``(N, 6, H, W)``: channels ``0:3`` are frame ``t-1`` and ``3:6`` are frame
``t``. Both frames are passed through the shared backbone once; ``g_prev`` is
computed from frame ``t-1`` (detached), fused into frame ``t``, and the
detection head is supervised on frame ``t`` only. The description of frame
``t`` is supervised by its own auxiliary loss and becomes the state for the
next pair.
"""

import torch
from mmcv.runner import auto_fp16
from mmcv.utils import build_from_cfg

from ...core.bbox import bbox2result
from ..builder import DETECTORS, MODELS, build_backbone, build_head, build_neck
from .base import BaseDetector


@DETECTORS.register_module()
class VideoRetinaNet(BaseDetector):
    """Single-stage video detector with global semantic state passing.

    Args:
        backbone (dict): Backbone config.
        neck (dict | None): Neck config.
        bbox_head (dict): Detection head config.
        global_head (dict | None): Global description head config. If None,
            no description head is built and temporal fusion is disabled.
        temporal_fusion (dict | None): Temporal fusion module config.
        train_cfg (dict | None): Training config forwarded to bbox_head.
        test_cfg (dict | None): Testing config forwarded to bbox_head.
        pretrained (str | None): Deprecated; use ``init_cfg`` instead.
        init_cfg (dict | list[dict] | None): Initialization config.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 bbox_head=None,
                 global_head=None,
                 temporal_fusion=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(VideoRetinaNet, self).__init__(init_cfg=init_cfg)
        self.backbone = build_backbone(backbone)
        if neck is not None:
            self.neck = build_neck(neck)
        else:
            self.neck = None
        if bbox_head is None:
            raise ValueError('bbox_head must be provided for VideoRetinaNet')
        bbox_head.update(train_cfg=train_cfg, test_cfg=test_cfg)
        self.bbox_head = build_head(bbox_head)
        if global_head is not None:
            self.global_head = build_head(global_head)
        else:
            self.global_head = None
        if temporal_fusion is not None and global_head is not None:
            self.temporal_fusion = build_from_cfg(temporal_fusion, MODELS)
        else:
            self.temporal_fusion = None

        if pretrained is not None:
            # Keep compatibility with mmdet 2.x style config.
            self.backbone.init_cfg = dict(
                type='Pretrained', checkpoint=pretrained)

    @property
    def with_global_head(self):
        return getattr(self, 'global_head', None) is not None

    def init_weights(self, pretrained=None):
        """Initialize backbone, neck and heads."""
        if pretrained is not None:
            self.backbone.init_cfg = dict(
                type='Pretrained', checkpoint=pretrained)
        super(VideoRetinaNet, self).init_weights()
        if self.neck is not None:
            self.neck.init_weights()
        self.bbox_head.init_weights()
        if self.global_head is not None:
            self.global_head.init_weights()
        if self.temporal_fusion is not None:
            self.temporal_fusion.init_weights()

    @auto_fp16()
    def extract_feat(self, img, g_prev=None):
        """Extract neck features for a single-frame batch.

        Args:
            img (Tensor): Images of shape (N, 3, H, W).
            g_prev (Tensor | None): Previous-frame description (N, feat_dim).

        Returns:
            list[Tensor]: Features fed to the detection head.
        """
        x = self.backbone(img)
        if self.temporal_fusion is not None and g_prev is not None:
            x = self.temporal_fusion(x, g_prev)
        if self.with_neck:
            x = self.neck(x)
        return x

    @staticmethod
    def _split_pair_images(img):
        """Split a ``(N, 6, H, W)`` pair tensor into prev/current tensors."""
        if img.dim() != 4 or img.size(1) != 6:
            raise ValueError(
                'VideoRetinaNet training expects img of shape (N, 6, H, W), '
                f'got {tuple(img.shape)}')
        n = img.size(0)
        img = img.view(n * 2, 3, img.size(2), img.size(3))
        return img[0::2], img[1::2]

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Training forward on consecutive-frame pairs.

        ``img`` is ``(N, 6, H, W)`` and ``img_metas`` is the list of ``N``
        meta dicts of the current frames. Ground-truth annotations correspond
        to the current frames only.
        """
        img_prev, img_cur = self._split_pair_images(img)
        n = img_prev.size(0)
        assert len(img_metas) == n, \
            'img_metas length must match batch size'

        # Shared backbone over both frames (2N images).
        x_all = self.backbone(torch.cat([img_prev, img_cur], dim=0))
        x_prev = [feat[:n] for feat in x_all]
        x_cur_backbone = [feat[n:] for feat in x_all]

        losses = dict()
        if self.with_global_head:
            # Description of frame t-1 is a constant w.r.t. current detection.
            g_prev = self.global_head(x_prev).detach()
            # Description of frame t is supervised for semantic awareness.
            g_cur = self.global_head(x_cur_backbone)
            if gt_labels is not None:
                losses.update(self.global_head.loss(g_cur, gt_labels))
            if self.temporal_fusion is not None:
                x_cur = self.temporal_fusion(x_cur_backbone, g_prev)
            else:
                x_cur = x_cur_backbone
        else:
            x_cur = x_cur_backbone

        if self.with_neck:
            x_cur = self.neck(x_cur)

        losses.update(
            self.bbox_head.forward_train(x_cur, list(img_metas), gt_bboxes,
                                         gt_labels, gt_bboxes_ignore))
        return losses

    def simple_test(self, img, img_metas, g_prev=None, rescale=False, **kwargs):
        """Test a single-frame batch, optionally conditioned on ``g_prev``."""
        x = self.extract_feat(img, g_prev=g_prev)
        bbox_list = self.bbox_head.simple_test(x, img_metas, rescale=rescale)
        return [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in bbox_list
        ]

    def aug_test(self, imgs, img_metas, rescale=False, **kwargs):
        """Test-time augmentation: average bbox results over augmented views.

        Temporal state (``g_prev``) is not used here; TTA is intended as a
        plain per-frame augmentation path.
        """
        assert len(imgs) == len(img_metas)
        bbox_results = None
        for img, meta in zip(imgs, img_metas):
            x = self.extract_feat(img)
            outs = self.bbox_head.simple_test(x, meta, rescale=rescale)
            cur = [
                bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
                for det_bboxes, det_labels in outs
            ]
            if bbox_results is None:
                bbox_results = cur
            else:
                for i in range(len(bbox_results)):
                    bbox_results[i] = [
                        (bbox_results[i][j] + cur[i][j]) / 2.0
                        for j in range(len(bbox_results[i]))
                    ]
        return bbox_results

    def forward_test(self, imgs, img_metas, g_prev=None, **kwargs):
        """Testing forward (single-frame or TTA), overriding BaseDetector.

        ``g_prev`` is honored in the single-augmentation case. Multi-aug
        testing falls back to the default TTA logic without temporal state.
        """
        for var, name in [(imgs, 'imgs'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError(f'{name} must be a list, but got {type(var)}')
        num_augs = len(imgs)
        if num_augs != len(img_metas):
            raise ValueError('num of augmentations != num of image meta')
        for img, img_meta in zip(imgs, img_metas):
            batch_size = len(img_meta)
            for img_id in range(batch_size):
                img_meta[img_id]['batch_input_shape'] = tuple(img.size()[-2:])

        if num_augs == 1:
            if 'proposals' in kwargs:
                kwargs['proposals'] = kwargs['proposals'][0]
            return self.simple_test(imgs[0], img_metas[0], g_prev=g_prev,
                                    **kwargs)
        else:
            return super().forward_test(imgs, img_metas, **kwargs)

    def forward(self, img, img_metas, return_loss=True, g_prev=None, **kwargs):
        if return_loss:
            return self.forward_train(img, img_metas, **kwargs)
        return self.forward_test(img, img_metas, g_prev=g_prev, **kwargs)

    def train_step(self, data, optimizer):
        """Training step; strips the optional ``g_prev`` key if present."""
        data.pop('g_prev', None)
        return super().train_step(data, optimizer)

    def val_step(self, data, optimizer=None):
        return self.train_step(data, optimizer)

    @torch.no_grad()
    def get_global_feature(self, img):
        """Compute the description vector of a single-frame batch (inference)."""
        assert self.with_global_head, 'global_head is not configured'
        self.eval()
        x = self.backbone(img)
        return self.global_head(x)
