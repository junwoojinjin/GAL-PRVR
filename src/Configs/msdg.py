import os
import yaml

ALL_COLLECTIONS = ['tvr', 'activitynet', 'charades', 'qvhighlights']

DATASET_SHORT_TO_COLLECTION = {
    'tvr': 'tvr',
    'act': 'activitynet',
    'cha': 'charades',
    'qvh': 'qvhighlights',
}


def get_msdg_cfg(source_datasets: list) -> dict:
    """Generate config for multi-source domain generalization training.

    Args:
        source_datasets: list of short dataset names (e.g. ['tvr', 'act', 'cha'])
    """
    source_collections = [DATASET_SHORT_TO_COLLECTION[d] for d in source_datasets]
    target_collections = [c for c in ALL_COLLECTIONS if c not in source_collections]
    collection_name = '_'.join(source_collections)

    cfg = {}
    cfg['model_name'] = 'gal_msdg'
    cfg['dataset_name'] = 'msdg'
    cfg['seed'] = 9527
    # Repo root — only a fallback base for results output (override with --results_root or $PRVR_ROOT).
    cfg['root'] = os.environ.get(
        'PRVR_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    # Dataset root holding {tvr,activitynet,charades,qvhighlights}/ (override with --data_root or $PRVR_DATA_ROOT).
    cfg['data_root'] = os.environ.get('PRVR_DATA_ROOT', './dataset')

    cfg['visual_feature'] = 'clip'
    cfg['collection'] = collection_name
    cfg['source_datasets'] = source_collections   # collection-level names
    cfg['cross_datasets'] = target_collections    # unseen target domains
    cfg['map_size'] = 32

    cfg['model_root'] = os.path.join(cfg['root'], 'results', 'msdg'+collection_name, cfg['model_name'])
    cfg['ckpt_path'] = os.path.join(cfg['model_root'], 'ckpt')
    cfg['tb_dir'] = os.path.join(cfg['root'], 'results', 'msdg'+collection_name, cfg['model_name'])

    cfg['sft_factor'] = 0.2
    cfg['frame_fps'] = 3.0

    cfg['num_workers'] = 32
    cfg['batchsize'] = 256
    cfg['pin_memory'] = True

    cfg['lr'] = 2e-4
    cfg['lr_warmup_proportion'] = 0.01
    cfg['wd'] = 0.01
    cfg['margin'] = 0.15

    cfg['n_epoch'] = 100
    cfg['max_es_cnt'] = 100
    cfg['val_interval'] = 1
    cfg['hard_negative_start_epoch'] = 20
    cfg['hard_pool_size'] = 20
    cfg['use_hard_negative'] = False
    cfg['loss_factor'] = [0.05, 0.05]   # [0]=anchored NCE weight, [1]=adaptive NCE weight
    cfg['risk_temperature'] = 1.0       # PSBS temperature (tau)
    cfg['CLIP_regularization_factor'] = 1.0

    cfg['eval_query_bsz'] = 50
    cfg['eval_context_bsz'] = 100

    cfg['max_desc_l'] = 77
    cfg['max_ctx_l'] = 128
    cfg['sub_feat_size'] = 768
    cfg['q_feat_size'] = 768
    cfg['visual_feat_dim'] = 768
    cfg['max_position_embeddings'] = 300
    cfg['hidden_size'] = 768
    cfg['n_heads'] = 4
    cfg['input_drop'] = 0.2
    cfg['drop'] = 0.2
    cfg['initializer_range'] = 0.02

    cfg['grad_accum_steps'] = 1

    # Cross-modal relational distillation: distill frozen CLIP text (teacher) inter-query
    # relational structure into the task-video student via a top-K margin objective.
    cfg['lambda_distill_margin_video'] = 0.5   # relational distillation weight
    cfg['top_k_ratio_text_distill']    = 0.4   # top-K text neighbors = 40% of batch query count
    cfg['margin_text_distill']         = 0.05  # distillation margin (dead-zone for small oscillation)

    cfg['use_gated_residual'] = True
    # Score fusion: fixed weight for the CLIP-aligned branch; (1-w) -> task-specific branch.
    cfg['fixed_score_weight'] = 0.6

    # early-stopping patience (source-combined criterion)
    cfg['patience'] = 5

    return cfg


def save_msdg_cfg(cfg):
    os.makedirs(cfg['model_root'], exist_ok=True)
    os.makedirs(cfg['ckpt_path'], exist_ok=True)
    with open(os.path.join(cfg['model_root'], 'hyperparams.yaml'), 'w') as f:
        yaml.dump(cfg, f)
