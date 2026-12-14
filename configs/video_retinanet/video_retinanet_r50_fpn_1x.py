# Full training config: VideoRetinaNet on frame pairs.
# Before training, prepare a manifest (see README): a .pkl/.json list where
# each item is {'prev': frame_info, 'cur': frame_info} with frame_info holding
# 'filename', 'width', 'height' and 'ann' (bboxes/labels) for the current frame.
_base_ = [
    'video_retinanet_r50_fpn.py',
    '../_base_/datasets/coco_detection.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

# ---- dataset: consecutive frame pairs ----
data_root = 'data/video/'
classes = ('person', 'car', 'dog')  # EDIT: your dataset's classes
num_classes = len(classes)

model = dict(bbox_head=dict(num_classes=num_classes),
             global_head=dict(num_classes=num_classes))

dataset_type = 'VideoFramePairDataset'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug',
         img_scale=(1333, 800),
         flip=False,
         transforms=[
             dict(type='Resize', keep_ratio=True),
             dict(type='RandomFlip'),
             dict(type='Normalize', **img_norm_cfg),
             dict(type='Pad', size_divisor=32),
             dict(type='ImageToTensor', keys=['img']),
             dict(type='Collect', keys=['img']),
         ])
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        ann_file='annotations/train_pairs.pkl',
        img_prefix='train/',
        classes=classes,
        data_root=data_root,
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        ann_file='annotations/val_pairs.pkl',
        img_prefix='val/',
        classes=classes,
        data_root=data_root,
        test_mode=True,
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        ann_file='annotations/test_pairs.pkl',
        img_prefix='test/',
        classes=classes,
        data_root=data_root,
        test_mode=True,
        pipeline=test_pipeline),
)

evaluation = dict(interval=1, metric='bbox')
