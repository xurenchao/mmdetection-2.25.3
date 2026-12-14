# Full training config: Video AutoAssign on consecutive frame pairs.
# Manifest format is the same as for VideoRetinaNet (see docs/video_retinanet.md):
# list of {'prev': frame_info, 'cur': frame_info} entries.
_base_ = [
    'video_autoassign_r50_fpn.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

data_root = 'data/video/'
classes = ('person', 'car', 'dog')  # EDIT: your dataset's classes
num_classes = len(classes)

model = dict(
    bbox_head=dict(num_classes=num_classes),
    global_head=dict(num_classes=num_classes))

dataset_type = 'VideoFramePairDataset'
# Original AutoAssign uses Caffe normalization (BGR, no std scaling).
img_norm_cfg = dict(
    mean=[102.9801, 115.9465, 122.7717], std=[1.0, 1.0, 1.0], to_rgb=False)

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

# AutoAssign optimizer / schedule (Caffe BN: no weight decay on norm layers).
optimizer = dict(lr=0.01, paramwise_cfg=dict(norm_decay_mult=0.))
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=1.0 / 1000,
    step=[8, 11])
total_epochs = 12
evaluation = dict(interval=1, metric='bbox')
