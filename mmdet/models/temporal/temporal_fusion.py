# Copyright (c) OpenMMLab. All rights reserved.
"""Temporal fusion module.

This module conditions the current frame's multi-scale backbone features on the
global description vector ``g_prev`` produced from the *previous* frame. It is
placed between the backbone and the neck, so the backbone / neck / head
definitions remain untouched.

The conditioning uses a FiLM-style gating: ``g_prev`` is mapped to a per-channel
scale and shift, which are broadcast over the spatial dimensions of every
backbone level. A learnable gate controls how much temporal information is
injected, so the module can fall back to the plain frame features when no
previous frame is available (e.g. the first frame of a sequence).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule

from ..builder import MODELS


@MODELS.register_module()
class TemporalFusion(BaseModule):
    """Inject a previous-frame global vector into current-frame features.

    Args:
        in_channels (list[int]): Channel numbers of the input multi-scale
            features (one entry per backbone level).
        feat_dim (int): Dimension of the incoming global description vector.
        use_gate (bool): Whether to learn a per-channel injection gate.
            If False, the transformation is applied with full strength.
        init_cfg (dict | list[dict] | None): Initialization config.
    """

    def __init__(self,
                 in_channels,
                 feat_dim=256,
                 use_gate=True,
                 init_cfg=None):
        super(TemporalFusion, self).__init__(init_cfg)
        self.in_channels = list(in_channels)
        self.feat_dim = feat_dim
        self.use_gate = use_gate

        # Map g_prev -> (scale, shift) for every level.
        self.scale_proj = nn.ModuleList([
            nn.Linear(feat_dim, ch) for ch in self.in_channels
        ])
        self.shift_proj = nn.ModuleList([
            nn.Linear(feat_dim, ch) for ch in self.in_channels
        ])
        if use_gate:
            self.gate_proj = nn.ModuleList([
                nn.Linear(feat_dim, ch) for ch in self.in_channels
            ])

    def forward(self, x, g_prev=None):
        """Forward.

        Args:
            x (list[Tensor]): Current-frame multi-scale features, each
                (N, C_l, H_l, W_l).
            g_prev (Tensor | None): Previous-frame description vector of
                shape (N, feat_dim). When None (first frame), ``x`` is
                returned unchanged.

        Returns:
            list[Tensor]: Fused features with the same shapes as ``x``.
        """
        if g_prev is None:
            return list(x)

        assert isinstance(x, (list, tuple)), \
            'TemporalFusion expects a list of multi-scale features'
        assert g_prev.shape[-1] == self.feat_dim, \
            f'g_prev last dim {g_prev.shape[-1]} != feat_dim {self.feat_dim}'

        out = []
        for i, feat in enumerate(x):
            n, ch = feat.size(0), feat.size(1)
            scale = self.scale_proj[i](g_prev).view(n, ch, 1, 1)
            shift = self.shift_proj[i](g_prev).view(n, ch, 1, 1)
            if self.use_gate:
                gate = torch.sigmoid(self.gate_proj[i](g_prev)).view(n, ch, 1, 1)
            else:
                gate = 1.0
            fused = feat * (1.0 + gate * (scale - 1.0)) + gate * shift
            out.append(fused)
        return out

    def init_weights(self):
        """Initialize so that fusion starts close to identity.

        The scale projections are initialized to produce ~1 and shifts/gates
        to produce ~0, so early training behaves like the plain backbone and
        the temporal signal is introduced gradually.
        """
        super(TemporalFusion, self).init_weights()
        for proj in self.scale_proj:
            nn.init.constant_(proj.weight, 0)
            nn.init.constant_(proj.bias, 1)
        for proj in self.shift_proj:
            nn.init.constant_(proj.weight, 0)
            nn.init.constant_(proj.bias, 0)
        if self.use_gate:
            for proj in self.gate_proj:
                nn.init.constant_(proj.weight, 0)
                nn.init.constant_(proj.bias, 0)
