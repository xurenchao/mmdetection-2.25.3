# Copyright (c) OpenMMLab. All rights reserved.
"""Global image description head.

This head is an *extra* head (in addition to the detection head). It maps the
multi-scale backbone features of a single frame to a compact feature vector
that serves as an abstract semantic description of the whole image. The vector
is meant to be carried over to the next frame to improve temporal / semantic
coherence of detection.

To make the description meaningful, during training the vector is supervised
by a multi-label classification objective: predict which object categories are
present in the frame. The feature vector itself (``feat_dim``-d) is what gets
passed to the next frame; the classifier is only an auxiliary supervision
signal and can be dropped at inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule

from ..builder import HEADS


@HEADS.register_module()
class GlobalFeatureHead(BaseModule):
    """Produce a compact global description vector for a whole image.

    Args:
        in_channels (list[int]): Channel numbers of the input multi-scale
            features (one entry per backbone level).
        feat_dim (int): Dimension of the output description vector.
        num_classes (int): Number of foreground classes, used only for the
            multi-label auxiliary supervision.
        loss_weight (float): Weight of the auxiliary multi-label loss.
        hidden_dim (int | None): Hidden dimension of the aggregator MLP.
            Defaults to ``feat_dim``.
        pooling (str): ``'mean'`` to average the per-level pooled features or
            ``'concat'`` to concatenate them before the MLP. Default: 'mean'.
        init_cfg (dict | list[dict] | None): Initialization config.
    """

    def __init__(self,
                 in_channels,
                 feat_dim=256,
                 num_classes=80,
                 loss_weight=0.1,
                 hidden_dim=None,
                 pooling='mean',
                 init_cfg=None):
        super(GlobalFeatureHead, self).__init__(init_cfg)
        assert pooling in ('mean', 'concat'), \
            f'pooling must be mean or concat, got {pooling}'
        self.in_channels = list(in_channels)
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.loss_weight = loss_weight
        self.pooling = pooling

        hidden_dim = hidden_dim or feat_dim
        if pooling == 'concat':
            in_dim = feat_dim * len(self.in_channels)
        else:
            in_dim = feat_dim

        # Per-level channel projection to a common width, then aggregate.
        self.level_proj = nn.ModuleList([
            nn.Conv2d(ch, feat_dim, kernel_size=1) for ch in self.in_channels
        ])
        self.aggregator = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feat_dim),
        )
        # Auxiliary classifier: shapes the description to be class-aware.
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        """Forward.

        Args:
            x (list[Tensor]): Multi-scale features, each of shape
                (N, C_l, H_l, W_l).

        Returns:
            Tensor: Global description vector of shape (N, feat_dim).
        """
        assert isinstance(x, (list, tuple)), \
            'GlobalFeatureHead expects a list of multi-scale features'
        pooled = []
        for feat, proj in zip(x, self.level_proj):
            # (N, C_l, H_l, W_l) -> (N, feat_dim, 1, 1) -> (N, feat_dim)
            pooled.append(F.adaptive_avg_pool2d(proj(feat), 1).flatten(1))
        if self.pooling == 'concat':
            agg = torch.cat(pooled, dim=1)
        else:
            agg = sum(pooled) / len(pooled)
        g = self.aggregator(agg)  # (N, feat_dim)
        return g

    def loss(self, g, gt_labels, img_metas=None, **kwargs):
        """Auxiliary multi-label loss on the description vector.

        Args:
            g (Tensor): Description vector of shape (N, feat_dim).
            gt_labels (list[Tensor]): Per-image foreground class indices.

        Returns:
            dict[str, Tensor]: ``loss_global`` term.
        """
        device = g.device
        n = g.size(0)
        target = torch.zeros((n, self.num_classes), device=device)
        for i, labels in enumerate(gt_labels):
            if labels is None or labels.numel() == 0:
                continue
            labels = labels.long().to(device)
            target[i, labels] = 1.0
        logits = self.classifier(g)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        return dict(loss_global=loss * self.loss_weight)
