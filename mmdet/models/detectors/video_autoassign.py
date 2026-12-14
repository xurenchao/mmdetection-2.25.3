# Copyright (c) OpenMMLab. All rights reserved.
"""Video AutoAssign detector: temporal fusion + AutoAssign label assignment.

This detector combines the two pieces already present in the project:

* :class:`VideoRetinaNet` — the global-description head and FiLM temporal
  fusion between backbone and neck, operating on consecutive-frame pairs.
* :class:`AutoAssignHead` — the differentiable label assignment head from
  `AutoAssign <https://arxiv.org/abs/2007.03496>`_.

``VideoRetinaNet`` is fully generic with respect to the detection head: its
training path calls ``self.bbox_head.forward_train(...)`` (which delegates to
``BaseDenseHead.forward_train`` → ``self(x)`` → ``self.loss(*outs, ...)``),
and its test path calls ``self.bbox_head.simple_test(...)``. ``AutoAssignHead``
emits three outputs ``(cls_scores, bbox_preds, objectnesses)`` and its ``loss``
accepts exactly those three, so it plugs into the same interface without any
change to the temporal logic. This class therefore only provides a dedicated
name and a helpful docstring; all behaviour is inherited.

Configure ``bbox_head=dict(type='AutoAssignHead', ...)`` and use the
``VideoFramePairDataset`` frame-pair data pipeline (see
``configs/video_autoassign/``).
"""

from ..builder import DETECTORS
from .video_retinanet import VideoRetinaNet


@DETECTORS.register_module()
class VideoAutoAssign(VideoRetinaNet):
    """AutoAssign detector with global feature sharing across frames."""

    pass
