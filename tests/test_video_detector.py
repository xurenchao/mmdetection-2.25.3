"""Smoke tests for the video detector modules (no real data needed).

Run after installing mmdet's environment::

    python tests/test_video_detector.py

These tests build the modules from configs with lightweight backbone settings
and check that the train and test forward passes produce losses / detections.
"""

import numpy as np
import torch

from mmdet.models.builder import build_backbone, build_head
from mmcv.utils import build_from_cfg
from mmdet.models.builder import MODELS
from mmdet.models.temporal import GlobalFeatureHead, TemporalFusion


def test_global_feature_head():
    head = GlobalFeatureHead(in_channels=[8, 16], feat_dim=32, num_classes=5)
    x = [torch.randn(2, 8, 16, 16), torch.randn(2, 16, 8, 8)]
    g = head(x)
    assert g.shape == (2, 32), g.shape
    loss = head.loss(g, [torch.tensor([0, 2]), torch.tensor([1])])
    assert 'loss_global' in loss
    assert loss['loss_global'].ndim == 0
    print('test_global_feature_head OK')


def test_temporal_fusion():
    fusion = TemporalFusion(in_channels=[8, 16], feat_dim=32)
    x = [torch.randn(2, 8, 16, 16), torch.randn(2, 16, 8, 8)]
    g = torch.randn(2, 32)
    out = fusion(x, g)
    assert len(out) == 2
    assert out[0].shape == x[0].shape
    out_none = fusion(x, None)
    assert torch.allclose(out_none[0], x[0])
    print('test_temporal_fusion OK')


def test_build_from_config():
    """Check that all new classes are registered under the right registries."""
    backbone = build_backbone(dict(
        type='ResNet', depth=18, out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=True), norm_eval=True))
    global_head = build_head(dict(
        type='GlobalFeatureHead', in_channels=[64, 128, 256, 512],
        feat_dim=256, num_classes=10))
    fusion = build_from_cfg(
        dict(type='TemporalFusion', in_channels=[64, 128, 256, 512],
             feat_dim=256), MODELS)
    assert isinstance(global_head, GlobalFeatureHead)
    assert isinstance(fusion, TemporalFusion)
    print('test_build_from_config OK')


def test_video_autoassign_registration():
    """VideoAutoAssign must be registered and subclass VideoRetinaNet."""
    from mmdet.models.detectors import VideoAutoAssign, VideoRetinaNet
    assert issubclass(VideoAutoAssign, VideoRetinaNet)
    print('test_video_autoassign_registration OK')


if __name__ == '__main__':
    test_global_feature_head()
    test_temporal_fusion()
    test_build_from_config()
    test_video_autoassign_registration()
    print('All smoke tests passed.')
