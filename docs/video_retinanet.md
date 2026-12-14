# Video RetinaNet：带整图语义状态传递的视频检测器

本实现基于 mmdetection 2.25.3，用户的思路是：**在标准 backbone + neck + head 检测结构之外，额外增加一个 head 输出对整张图片的抽象描述（特征向量），并把该向量送到下一帧，以提升检测在时序上的语义连贯性。**

## 设计结构

```
帧 t 图像 ─┐
          ├─ backbone(共享) ──> 多尺度特征 ──> GlobalFeatureHead ──> g_t (整图描述向量)
帧 t-1 图像┘                          │
                                     │ g_{t-1} (来自上一帧, detach)
                                     ▼
                             TemporalFusion (FiLM 门控, backbone 后 / neck 前)
                                     │
                                     ▼
                                   FPN neck ──> RetinaHead ──> 检测框
```

- **严格保留** `backbone + neck + head` 定义：`VideoRetinaNet` 继承 `BaseDetector`，检测部分与 `SingleStageDetector`（RetinaNet）一致。
- **GlobalFeatureHead**（`mmdet/models/temporal/global_feature_head.py`，注册到 `HEADS`）：把 backbone 的多尺度特征经 1×1 卷积投影 + 自适应平均池化 + MLP 聚合为 `(N, feat_dim)` 的整图描述向量 `g`。为了让 `g` 有语义，训练时用"图中出现的类别集合"做多标签 BCE 辅助监督（`loss_global`），辅助分类头在推理时可不用。
- **TemporalFusion**（`mmdet/models/temporal/temporal_fusion.py`，注册到 `MODELS`）：用上一帧的 `g_{t-1}` 经线性层生成每个尺度的逐通道 scale/shift，以 FiLM 门控方式注入当前帧 backbone 特征，门控初始化为 0，使训练初期退化为原始特征、逐步引入时序信息。第一帧无 `g_prev` 时原样返回。
- **位置**：fusion 在 backbone 之后、neck 之前，因此不改 backbone/neck/head 任何接口。
- **监督**：训练样本为相邻帧对 `(t-1, t)`，检测损失只在当前帧 `t` 上计算；`g_{t-1}` 被 detach，作为常量状态注入。
- **推理**：`tools/test_video.py` 按顺序逐帧处理，把上一帧的描述向量 `g_prev` 传给下一帧的 `simple_test`，检测完再更新状态。

## 新增/修改文件

| 文件 | 作用 |
|---|---|
| `mmdet/models/temporal/global_feature_head.py` | 整图描述 head + 辅助多标签损失 |
| `mmdet/models/temporal/temporal_fusion.py` | FiLM 门控时序融合模块 |
| `mmdet/models/temporal/__init__.py` | 触发注册 |
| `mmdet/models/detectors/video_retinanet.py` | 视频检测器（backbone→fusion→neck→head） |
| `mmdet/datasets/video_frame_pair.py` | 相邻帧对数据集（一致增强、通道拼接） |
| `mmdet/models/__init__.py`、`mmdet/models/detectors/__init__.py`、`mmdet/datasets/__init__.py` | 注册接入 |
| `configs/video_retinanet/video_retinanet_r50_fpn.py` | 模型配置 |
| `configs/video_retinanet/video_retinanet_r50_fpn_1x.py` | 完整训练配置示例 |
| `tools/test_video.py` | 顺序视频推理示例 |
| `tests/test_video_detector.py` | 冒烟测试 |

## 数据准备

训练需要一个 **manifest**（`mmcv.dump` 的 pkl 或 json），是一个列表，每项为相邻帧对：

```python
[
    {
        'prev': {'filename': 'seq1/0001.jpg', 'width': 1280, 'height': 720,
                 'ann': {'bboxes': <ndarray (n,4)>, 'labels': <ndarray (n,)>}},
        'cur':  {'filename': 'seq1/0002.jpg', 'width': 1280, 'height': 720,
                 'ann': {'bboxes': <ndarray (n,4)>, 'labels': <ndarray (n,)>}},
    },
    ...
]
```

- 检测标注取 `cur` 帧；`prev` 帧仅作时序上下文。
- 图片路径 = `data_root + img_prefix + filename`。
- 编辑 `configs/video_retinanet/video_retinanet_r50_fpn_1x.py` 中的 `classes`、`data_root`、manifest 路径。

## 训练 / 推理

```bash
# 训练（环境装好后）
python tools/train.py configs/video_retinanet/video_retinanet_r50_fpn_1x.py

# 顺序推理（逐帧传递 g_prev）
python tools/test_video.py \
    configs/video_retinanet/video_retinanet_r50_fpn.py \
    checkpoints/video_retinanet.pth \
    --frames-dir data/video/test/seq1 --out results.pkl

# 冒烟测试（注册 / 前向）
python tests/test_video_detector.py
```

## AutoAssign 版本

工程内已包含 AutoAssign（可微标签分配）实现。把时序融合套用到 AutoAssign 只需把检测头换成 `AutoAssignHead`——`VideoRetinaNet` 的训练/测试路径对检测头是通用的（`BaseDenseHead.forward_train` 会把 `self(x)` 的全部输出透传给 `loss`，`AutoAssignHead` 的 `(cls_scores, bbox_preds, objectnesses)` 三输出正好匹配其 `loss`），因此新增了一个专用类型 `VideoAutoAssign`（`mmdet/models/detectors/video_autoassign.py`，继承 `VideoRetinaNet`，仅换注册名）。

配置与设计保持一致（Caffe 预训练 backbone、FPN Caffe2Xavier、GIoU loss、12 epoch step 学习率）：

- `configs/video_autoassign/video_autoassign_r50_fpn.py`（模型）
- `configs/video_autoassign/video_autoassign_r50_fpn_1x.py`（完整训练，帧对数据集）

```bash
python tools/train.py configs/video_autoassign/video_autoassign_r50_fpn_1x.py
python tools/test_video.py \
    configs/video_autoassign/video_autoassign_r50_fpn.py \
    checkpoints/video_autoassign.pth \
    --frames-dir data/video/test/seq1 --out results.pkl
```

## 备注

- 目前环境未安装 torch/mmcv（按用户要求暂不安装），代码已通过 `py_compile` 语法检查。
- `GlobalFeatureHead` 的辅助多标签损失权重可在配置里用 `loss_weight` 调整（默认 0.1）；设为 0 即只保留特征、不施加语义监督。
- 该模块对单阶段/两阶段检测头通用：把 `VideoRetinaNet` 中的 `bbox_head` 换成任意检测 head、`neck` 换成任意 neck 即可，时序融合与整图描述部分不变（AutoAssign 版本即为例证）。
