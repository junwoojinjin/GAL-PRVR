import os
import random
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset


def _worker_init_fn(worker_id, seed):
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)

from Datasets.data_provider import (Dataset4PRVR, VisDataSet4PRVR, TxtDataSet4PRVR,
                                    collate_train, collate_frame_val, collate_text_val, read_video_ids)


def _make_dataloader(dataset, batch_size, shuffle, pin_memory, num_workers, collate_fn, seed=0):
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=lambda wid: _worker_init_fn(wid, seed),
    )


def _get_collection_paths(rootpath, collection, visual_feature):
    """Return (visual_feat_path, text_feat_path) for a given collection."""
    
    visual = os.path.join(rootpath, collection, 'FeatureData', visual_feature,
                            f'{collection}_clip_L14.h5')
    text   = os.path.join(rootpath, collection, 'TextData', f'{collection}_clip_L14.h5')
    
    return visual, text


def _get_caption_file(rootpath, collection, split):
    """Return caption .txt path for a given collection and split.

    QVHighlights caption files use 'qvhighlight' as the prefix
    (e.g. qvhighlighttrain.caption.txt), not the full collection name.
    """
    prefix = 'qvhighlight' if collection == 'qvhighlights' else collection
    return os.path.join(rootpath, collection, 'TextData', f'{prefix}{split}.caption.txt')


def _get_timestamp_path(rootpath, collection, split):
    """Return (timestamp_file_path_or_None, dataset_format) for a collection/split.

    QVHighlights uses:
    - 'highlight_{split}_release.jsonl' (not '{collection}_{split}_release.jsonl')
    - 'qvh' format: JSONL keys are 'vid' and 'relevant_windows'
    - test split is 'test', not 'test_public'

    All other datasets use:
    - '{collection}_{split}_release.jsonl'
    - 'tvr' format: JSONL keys are 'vid_name' and 'ts'
    - test split is 'test_public'
    """
    if collection == 'qvhighlights':
        prefix = 'highlight'
        fmt    = 'qvh'
    else:
        prefix = collection
        fmt    = 'tvr'
        if split == 'test':
            split = 'test_public'
    path = os.path.join(rootpath, collection, f'{prefix}_{split}_release.jsonl')
    return (path if os.path.exists(path) else None), fmt


def get_datasets(cfg):
    rootpath = cfg['data_root']
    collection = cfg['collection']
    cross_datasets = cfg['cross_datasets']
    visual_feature = cfg['visual_feature']

    visual_feat_path, text_feat_path = _get_collection_paths(rootpath, collection, visual_feature)
    ts_format = cfg.get('timestamp_format', 'tvr')

    caption_files = {
        'train': _get_caption_file(rootpath, collection, 'train'),
        'val':   _get_caption_file(rootpath, collection, 'val'),
        'test':  _get_caption_file(rootpath, collection, 'test'),
    }

    train_ts_file, _ = _get_timestamp_path(rootpath, collection, 'train')
    val_ts_file,   _ = _get_timestamp_path(rootpath, collection, 'val')
    test_ts_file,  _ = _get_timestamp_path(rootpath, collection, 'test')

    # Train dataset
    train_dataset = Dataset4PRVR(
        caption_files['train'], visual_feat_path, text_feat_path, cfg,
        timestamp_file=train_ts_file, dataset_format=ts_format)

    # Validation datasets
    val_text_dataset = TxtDataSet4PRVR(
        caption_files['val'], text_feat_path, cfg,
        timestamp_file=val_ts_file, dataset_format=ts_format)
    val_video_ids = read_video_ids(caption_files['val'])
    val_video_dataset = VisDataSet4PRVR(
        visual_feat_path, cfg, video_ids=val_video_ids, timestamp_file=val_ts_file)

    # Test datasets
    test_video_ids = read_video_ids(caption_files['test'])
    test_vid_dataset = VisDataSet4PRVR(
        visual_feat_path, cfg, video_ids=test_video_ids, timestamp_file=test_ts_file)
    test_text_dataset = TxtDataSet4PRVR(
        caption_files['test'], text_feat_path, cfg,
        timestamp_file=test_ts_file, dataset_format=ts_format)

    # Cross-domain datasets
    cross_dataloaders = {}
    for cross_col in cross_datasets:
        cross_visual_path, cross_text_path = _get_collection_paths(rootpath, cross_col, visual_feature)
        cross_cap_file = _get_caption_file(rootpath, cross_col, 'test')
        cross_ts_file, cross_ts_fmt = _get_timestamp_path(rootpath, cross_col, 'test')

        cross_video_ids = read_video_ids(cross_cap_file)
        cross_video_dataset = VisDataSet4PRVR(cross_visual_path, cfg, video_ids=cross_video_ids)
        cross_text_dataset = TxtDataSet4PRVR(
            cross_cap_file, cross_text_path, cfg,
            timestamp_file=cross_ts_file, dataset_format=cross_ts_fmt)

        cross_dataloaders[cross_col] = [
            _make_dataloader(cross_video_dataset, cfg['batchsize'], False,
                             cfg['pin_memory'], cfg['num_workers'], collate_frame_val, cfg['seed']),
            _make_dataloader(cross_text_dataset, cfg['batchsize'], False,
                             cfg['pin_memory'], cfg['num_workers'], collate_text_val, cfg['seed']),
        ]

    train_loader = _make_dataloader(train_dataset, cfg['batchsize'], True,
                                    cfg['pin_memory'], cfg['num_workers'], collate_train, cfg['seed'])
    context_dataloader = _make_dataloader(val_video_dataset, cfg['eval_context_bsz'], False,
                                          cfg['pin_memory'], cfg['num_workers'], collate_frame_val, cfg['seed'])
    query_eval_loader = _make_dataloader(val_text_dataset, cfg['eval_query_bsz'], False,
                                         cfg['pin_memory'], cfg['num_workers'], collate_text_val, cfg['seed'])
    test_context_dataloader = _make_dataloader(test_vid_dataset, cfg['eval_context_bsz'], False,
                                               cfg['pin_memory'], cfg['num_workers'], collate_frame_val, cfg['seed'])
    test_query_eval_loader = _make_dataloader(test_text_dataset, cfg['eval_query_bsz'], False,
                                              cfg['pin_memory'], cfg['num_workers'], collate_text_val, cfg['seed'])

    return (cfg, train_loader, context_dataloader, query_eval_loader,
            test_context_dataloader, test_query_eval_loader, cross_dataloaders)


def _build_val_loaders(rootpath, collection, visual_feature, cfg):
    """Build (context_loader, query_loader) for a single source domain val split."""
    visual_path, text_path = _get_collection_paths(rootpath, collection, visual_feature)
    cap_val = _get_caption_file(rootpath, collection, 'val')
    ts_val, ts_fmt = _get_timestamp_path(rootpath, collection, 'val')

    val_video_ids = read_video_ids(cap_val)
    val_video_dataset = VisDataSet4PRVR(visual_path, cfg, video_ids=val_video_ids, timestamp_file=ts_val)
    val_text_dataset = TxtDataSet4PRVR(cap_val, text_path, cfg,
                                       timestamp_file=ts_val, dataset_format=ts_fmt)

    context_loader = _make_dataloader(val_video_dataset, cfg['eval_context_bsz'], False,
                                      cfg['pin_memory'], cfg['num_workers'], collate_frame_val, cfg['seed'])
    query_loader = _make_dataloader(val_text_dataset, cfg['eval_query_bsz'], False,
                                    cfg['pin_memory'], cfg['num_workers'], collate_text_val, cfg['seed'])
    return context_loader, query_loader


def get_multi_source_datasets(cfg, rank: int = 0, world_size: int = 1):
    """RW: build train/val/cross-domain dataloaders WITHOUT domain balancing.

    Pools 3 source datasets via ConcatDataset and samples uniformly at random.
    No per-domain oversampling. In-batch negatives span all source domains
    since the model has no domain awareness.
    """
    rootpath = cfg['data_root']
    visual_feature = cfg['visual_feature']
    source_collections = cfg['source_datasets']
    cross_collections = cfg['cross_datasets']

    train_datasets = []
    source_val_loaders = {}

    for collection in source_collections:
        visual_path, text_path = _get_collection_paths(rootpath, collection, visual_feature)
        cap_train = _get_caption_file(rootpath, collection, 'train')
        ts_train, ts_fmt = _get_timestamp_path(rootpath, collection, 'train')

        ds = Dataset4PRVR(cap_train, visual_path, text_path, cfg,
                          timestamp_file=ts_train, dataset_format=ts_fmt)
        train_datasets.append(ds)

        source_val_loaders[collection] = _build_val_loaders(rootpath, collection, visual_feature, cfg)

    # RW: plain ConcatDataset, uniform random sampling (DDP-aware)
    per_gpu_bsz = cfg['batchsize'] // world_size
    concat_ds = ConcatDataset(train_datasets)
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            concat_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        train_loader = DataLoader(
            dataset=concat_ds,
            batch_size=per_gpu_bsz,
            sampler=sampler,
            pin_memory=cfg['pin_memory'],
            num_workers=cfg['num_workers'],
            collate_fn=collate_train,
            drop_last=True,
            worker_init_fn=lambda wid: _worker_init_fn(wid, cfg['seed']),
        )
    else:
        train_loader = DataLoader(
            dataset=concat_ds,
            batch_size=per_gpu_bsz,
            shuffle=True,
            pin_memory=cfg['pin_memory'],
            num_workers=cfg['num_workers'],
            collate_fn=collate_train,
            drop_last=True,
            worker_init_fn=lambda wid: _worker_init_fn(wid, cfg['seed']),
        )

    # Target domain loaders (cross_dataloaders)
    cross_dataloaders = {}
    for collection in cross_collections:
        cross_visual_path, cross_text_path = _get_collection_paths(rootpath, collection, visual_feature)
        cross_cap_file = _get_caption_file(rootpath, collection, 'test')
        cross_ts_file, cross_ts_fmt = _get_timestamp_path(rootpath, collection, 'test')

        cross_video_ids = read_video_ids(cross_cap_file)
        cross_video_dataset = VisDataSet4PRVR(cross_visual_path, cfg, video_ids=cross_video_ids)
        cross_text_dataset = TxtDataSet4PRVR(cross_cap_file, cross_text_path, cfg,
                                             timestamp_file=cross_ts_file, dataset_format=cross_ts_fmt)

        cross_dataloaders[collection] = [
            _make_dataloader(cross_video_dataset, cfg['batchsize'], False,
                             cfg['pin_memory'], cfg['num_workers'], collate_frame_val, cfg['seed']),
            _make_dataloader(cross_text_dataset, cfg['batchsize'], False,
                             cfg['pin_memory'], cfg['num_workers'], collate_text_val, cfg['seed']),
        ]

    return train_loader, source_val_loaders, cross_dataloaders
