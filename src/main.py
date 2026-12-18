import os
import argparse
import logging
import numpy as np
import random
import sys
import time
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.distributed as dist
try:
    from torch.amp import GradScaler, autocast
    _NEW_AMP = True
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    _NEW_AMP = False

from Configs.builder import get_configs
from Models.builder import get_models
from Datasets.builder import get_datasets, get_multi_source_datasets
from Opts.builder import get_opts
from Losses.builder import get_losses
from Validations.builder import get_validations

from Utils.basic_utils import AverageMeter, BigFile, read_dict, log_config
from Utils.utils import set_seed, set_log, gpu, save_ckpt, load_ckpt

from torch.utils.tensorboard import SummaryWriter
root_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root_path)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Partially Relevant Video Retrieval")
    parser.add_argument('--gpu', default='0', type=str, help='specify gpu device (single-GPU / DataParallel only)')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--resume', default='', type=str)
    parser.add_argument('--model_name', default='', type=str, help='model name for saving')
    parser.add_argument('--val_interval', default=1, type=int, help='run validation every N epochs')
    parser.add_argument('--batch_size', default=None, type=int, help='override train dataloader batch size (total across all GPUs)')
    parser.add_argument('--max_desc_l', default=None, type=int, help='override max query token length (CLIP text feature truncation)')
    parser.add_argument('--grad_accum_steps', default=None, type=int, help='number of steps to accumulate gradients')
    parser.add_argument('--disable_amp', action='store_true', help='turn off mixed precision / autocast')
    parser.add_argument('--amp_dtype', default='bfloat16', choices=['float16', 'bfloat16'],
                        help='AMP autocast dtype (default: bfloat16)')
    # WandB
    parser.add_argument('--wandb_project', default='', type=str, help='WandB project name (empty = disabled)')
    parser.add_argument('--wandb_entity', default='', type=str, help='WandB entity name')
    parser.add_argument('--wandb_run_name', default='', type=str, help='WandB run name (default: model_name)')
    # MSDG
    parser.add_argument('--source_datasets', nargs='+', default=['tvr'],
                        help='source domain(s). single: --source_datasets act, multi: --source_datasets tvr act cha')
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='use deterministic CUDA ops for reproducibility (slower)')
    parser.add_argument('--lr', default=None, type=float, help='learning rate override')
    parser.add_argument('--max_es_cnt', type=int, default=None, help='early stopping patience (overrides config)')
    parser.add_argument('--seed', default=None, type=int, help='override random seed')
    # result root override + early-stop patience
    parser.add_argument('--results_root', default=None, type=str,
                        help='override results root (RW default: <root>/results_RW)')
    parser.add_argument('--data_root', default=None, type=str,
                        help='override dataset root holding {tvr,activitynet,charades,qvhighlights}/ '
                             '(default: config value / $PRVR_DATA_ROOT)')
    parser.add_argument('--patience', type=int, default=None,
                        help='RW dual early-stop patience (overrides config; default 5)')
    return parser


def train_one_epoch(epoch, train_loader, model, criterion, cfg, optimizer, scaler=None, wandb_run=None, is_main=True):

    if epoch >= cfg['hard_negative_start_epoch']:
        criterion.cfg['use_hard_negative'] = True
    else:
        criterion.cfg['use_hard_negative'] = False

    loss_meter = AverageMeter()
    metric_meters = {}

    model.train()

    train_bar = tqdm(train_loader, desc="epoch " + str(epoch), total=len(train_loader),
                    unit="batch", dynamic_ncols=True, disable=(not is_main))

    grad_accum_steps = max(int(cfg.get('grad_accum_steps', 1)), 1)
    # AMP: use_amp from cfg (scaler may be disabled for bfloat16)
    use_amp = cfg.get('use_amp', False)
    amp_dtype = torch.bfloat16 if cfg.get('amp_dtype', 'bfloat16') == 'bfloat16' else torch.float16
    scaler_enabled = scaler is not None and scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0

    n_iters = len(train_loader)
    log_interval = max(1, n_iters // 20)  # ~20 logs per epoch

    for idx, batch in enumerate(train_bar):

        batch = gpu(batch)
        with autocast('cuda', enabled=use_amp, dtype=amp_dtype) if _NEW_AMP else autocast(enabled=use_amp):
            model_outputs = model(batch)
            loss = criterion(model_outputs, batch)
            # Compensate DDP gradient averaging when using all_gather in forward:
            # GatherLayer.backward splits gradients per-rank, then DDP averages,
            # resulting in effective gradient = full_gradient / world_size.
            if dist.is_initialized() and dist.get_world_size() > 1:
                loss = loss * dist.get_world_size()
            loss = loss / grad_accum_steps

        # NaN/Inf guard: skip entire step (backward + optimizer) to avoid GradScaler crash
        if torch.isnan(loss) or torch.isinf(loss):
            if is_main:
                print(f"[WARNING] NaN/Inf loss at epoch {epoch} iter {idx} — skipping step.")
            optimizer.zero_grad(set_to_none=True)
            loss_scalar = 0.0
        else:
            if scaler_enabled:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_counter += 1
            step_now = False
            if accum_counter == grad_accum_steps:
                step_now = True
                accum_counter = 0
            elif idx == len(train_loader) - 1:
                step_now = True

            if step_now:
                if scaler_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_scalar = loss.detach().cpu().item() * grad_accum_steps
            # Undo world_size scaling for logging (show original loss value)
            if dist.is_initialized() and dist.get_world_size() > 1:
                loss_scalar = loss_scalar / dist.get_world_size()
        loss_meter.update(loss_scalar)

        extra_logs = getattr(criterion, 'logged_metrics', None)
        if isinstance(extra_logs, dict):
            for key, value in extra_logs.items():
                if value is None:
                    continue
                if key not in metric_meters:
                    metric_meters[key] = AverageMeter()
                metric_meters[key].update(float(value))

        if is_main:
            train_bar.set_description('exp: {} epoch:{:2d} iter:{:3d} loss:{:.4f}'.format(
                cfg['model_name'], epoch, idx, loss_scalar))

        # Iter-level wandb logging (~20 times per epoch, rank-0 only)
        if wandb_run is not None and (idx % log_interval == 0 or idx == n_iters - 1):
            import wandb
            global_step = epoch * n_iters + idx
            iter_log = {'Train_iter/loss': loss_scalar, 'iter_step': global_step}
            if isinstance(extra_logs, dict):
                for key, value in extra_logs.items():
                    if value is not None:
                        iter_log[f'Train_iter/{key}'] = float(value)
            wandb.log(iter_log)

    metric_avgs = {key: meter.avg for key, meter in metric_meters.items()}
    return loss_meter.avg, metric_avgs


def val_one_epoch(dataset_name, epoch, context_dataloader, query_eval_loader, model,
                  val_criterion, cfg, optimizer, best_val=None, loss_meter=None, logger=None,
                  tb_writer=None, wandb_run=None, wandb_prefix=''):
    """Run one validation epoch.

    Args:
        wandb_prefix: if set (e.g. 'source' or 'target'), WandB keys become
                      '{prefix}/{dataset_name}/...' instead of '{dataset_name}/...'
                      Used in MSDG mode to separate source/target metrics.
    """
    result = val_criterion(model, context_dataloader, query_eval_loader)
    val_meter, frame_stats = result if isinstance(result, tuple) else (result, None)

    es = False  # default: not an early-stop epoch
    sc = ''
    if best_val is not None:
        if val_meter[4] > best_val[4]:
            es = False
            sc = 'New Best Model !!!'
            best_val = val_meter
            save_ckpt(model, optimizer, cfg, os.path.join(cfg['model_root'], 'best.ckpt'), epoch, best_val)
        else:
            es = True
            sc = 'A Relative Failure Epoch'

    logger.info('==========================================================================================================')
    logger.info('Dataset: {} [{}]'.format(dataset_name, wandb_prefix if wandb_prefix else 'ssdg'))
    logger.info('Epoch: {:2d}    {}'.format(epoch, sc))
    if loss_meter is not None:
        logger.info('Average Loss: {:.4f}'.format(loss_meter))
    logger.info('R@1: {:.1f}'.format(val_meter[0]))
    logger.info('R@5: {:.1f}'.format(val_meter[1]))
    logger.info('R@10: {:.1f}'.format(val_meter[2]))
    logger.info('R@100: {:.1f}'.format(val_meter[3]))
    logger.info('Rsum: {:.1f}'.format(val_meter[4]))
    if best_val is not None:
        logger.info('Best: R@1: {:.1f} R@5: {:.1f} R@10: {:.1f} R@100: {:.1f} Rsum: {:.1f}'.format(
            best_val[0], best_val[1], best_val[2], best_val[3], best_val[4]))

    if frame_stats is not None and frame_stats.get('score_weights') is not None:
        sw = frame_stats['score_weights']
        logger.info('Score Weight Mean: {:.4f}  Std: {:.4f}'.format(sw['mean'], sw['std']))

    logger.info('==========================================================================================================')

    if tb_writer is not None:
        tb_key = f"{wandb_prefix}/{dataset_name}_R@Sum" if wandb_prefix else f"Val/{dataset_name}_R@Sum"
        tb_writer.add_scalar(tb_key, val_meter[4], epoch)

    if wandb_run is not None:
        import wandb
        prefix = f"{wandb_prefix}/{dataset_name}" if wandb_prefix else dataset_name
        log_dict = {
            f"{prefix}/total_Rsum": val_meter[4],
        }
        if frame_stats is not None:
            cs = frame_stats.get('clip_aligned')
            fs = frame_stats.get('task_specific')
            c9f1 = frame_stats.get('fixed_09_01')
            if cs is not None:
                log_dict.update({
                    f"{prefix}/clip_aligned_Rsum": cs[4],
                })
            if fs is not None:
                log_dict.update({
                    f"{prefix}/task_specific_Rsum": fs[4],
                })
            if c9f1 is not None:
                log_dict.update({
                    f"{prefix}/fixed_09_01_Rsum": c9f1[4],
                })
        log_dict["epoch"] = epoch
        wandb.log(log_dict)

    return val_meter, best_val, es


def validation(dataset_name, context_dataloader, query_eval_loader, model, val_criterion, cfg, logger, resume):

    result = val_criterion(model, context_dataloader, query_eval_loader)
    val_meter, _ = result if isinstance(result, tuple) else (result, None)

    logger.info('==========================================================================================================')
    logger.info('Dataset: {}'.format(dataset_name))
    logger.info('Testing from: {}'.format(resume))
    logger.info('R@1: {:.1f}'.format(val_meter[0]))
    logger.info('R@5: {:.1f}'.format(val_meter[1]))
    logger.info('R@10: {:.1f}'.format(val_meter[2]))
    logger.info('R@100: {:.1f}'.format(val_meter[3]))
    logger.info('Rsum: {:.1f}'.format(val_meter[4]))
    logger.info('==========================================================================================================')
    return val_meter


def main():
    args = build_arg_parser().parse_args()

    # -----------------------------------------------------------------------
    # DDP setup: torchrun sets LOCAL_RANK / WORLD_SIZE env vars automatically
    # -----------------------------------------------------------------------
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    is_dist = world_size > 1
    is_main = (local_rank == 0)

    if is_dist:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    elif 'CUDA_VISIBLE_DEVICES' not in os.environ:
        # Single-GPU / DataParallel fallback: honour --gpu flag
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    is_msdg = len(args.source_datasets) > 1
    cfg = get_configs(args.source_datasets)
    cfg.setdefault('grad_accum_steps', 1)

    if args.seed is not None:
        cfg['seed'] = args.seed

    if args.data_root is not None:
        cfg['data_root'] = args.data_root

    # RW: pick results root (CLI > default 'results_RW' for this codebase)
    results_root = args.results_root if args.results_root is not None \
        else os.path.join(cfg['root'], 'results_RW')
    cfg['results_root'] = results_root

    # For eval: auto-extract model_name from ckpt path, skip training HP overrides
    if args.eval and args.resume != '' and args.model_name == '':
        # e.g. .../GAL_act_s9527/best_combined.ckpt → GAL_act_s9527
        cfg['model_name'] = os.path.basename(os.path.dirname(args.resume))
        subdir = 'msdg_' + '_'.join(cfg.get('source_datasets', [])) if is_msdg else cfg['dataset_name']
        cfg['model_root'] = os.path.join(results_root, subdir, cfg['model_name'])
        cfg['ckpt_path'] = os.path.join(cfg['model_root'], 'ckpt')
        cfg['tb_dir'] = cfg['model_root']
    else:
        if args.model_name != '':
            cfg['model_name'] = args.model_name
            subdir = 'msdg_' + '_'.join(cfg.get('source_datasets', [])) if is_msdg else cfg['dataset_name']
            cfg['model_root'] = os.path.join(results_root, subdir, cfg['model_name'])
            cfg['ckpt_path'] = os.path.join(cfg['model_root'], 'ckpt')
            cfg['tb_dir'] = os.path.join(results_root, subdir, cfg['model_name'])

        if args.batch_size is not None:
            cfg['batchsize'] = args.batch_size  # total batch; sampler handles per-GPU split
        if args.max_desc_l is not None:
            cfg['max_desc_l'] = args.max_desc_l
        if args.grad_accum_steps is not None:
            cfg['grad_accum_steps'] = max(1, args.grad_accum_steps)
        if args.val_interval is not None:
            cfg['val_interval'] = max(1, args.val_interval)
        if args.lr is not None:
            cfg['lr'] = args.lr
        if args.max_es_cnt is not None:
            cfg['max_es_cnt'] = args.max_es_cnt
        if args.patience is not None:
            cfg['patience'] = args.patience

    if not args.eval:
        # All ranks create dirs (idempotent)
        os.makedirs(cfg['model_root'], exist_ok=True)
        os.makedirs(cfg['ckpt_path'], exist_ok=True)

        # Backup src code + config: rank-0 only to avoid race conditions
        if is_main:
            import yaml
            _ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            _backup_src(root_path, os.path.join(cfg['model_root'], f'src_{_ts}.zip'))
            with open(os.path.join(cfg['model_root'], f'config_{_ts}.yaml'), 'w') as f:
                yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

        # Logger with file handler
        logger = set_log(cfg['model_root'], 'log.txt')
    else:
        # Eval: console-only logger, no file/dir creation
        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
        logger = logging.getLogger()
    if not is_main:
        logger.handlers = []  # suppress file/console output on non-main ranks

    # TensorBoard: rank-0 only
    tb_writer = SummaryWriter(cfg['tb_dir']) if is_main else None

    mode_str = 'MSDG ({})'.format('+'.join(cfg.get('source_datasets', []))) if is_msdg else cfg['dataset_name']
    if is_main:
        logger.info('Partially Relevant Video Retrieval Training: {}'.format(mode_str))
        logger.info('DDP: world_size={} local_rank={}'.format(world_size, local_rank))

    # set seed (same on all ranks for consistent model init; data loading is handled by sampler)
    set_seed(cfg['seed'], cuda_deterministic=args.deterministic)
    if is_main:
        logger.info('set seed: {} (deterministic={})'.format(cfg['seed'], args.deterministic))
        logger.info('Hyper Parameter ......')
        logger.info(cfg)

    # dataset
    if is_main:
        logger.info('Loading Data ......')
    if is_msdg:
        train_loader, source_val_loaders, cross_dataloaders = \
            get_multi_source_datasets(cfg, rank=local_rank, world_size=world_size)
        context_dataloader = query_eval_loader = None
        test_context_dataloader = test_query_eval_loader = None
    else:
        cfg, train_loader, context_dataloader, query_eval_loader, \
            test_context_dataloader, test_query_eval_loader, cross_dataloaders = get_datasets(cfg)

    # model
    if is_main:
        logger.info('Loading Model ......')
    model = get_models(cfg)

    # initial
    current_epoch = -1
    es_cnt = 0

    if is_msdg:
        # early-stop state lives in _run_msdg_val function attributes
        _reset_msdg_val_state()
    else:
        best_val = [0., 0., 0., 0., 0.]
        cross_best_val = [[0., 0., 0., 0., 0.] for _ in cfg['cross_datasets']]

    if args.resume != '':
        if is_main:
            logger.info('Resume from {}'.format(args.resume))
        ckpt_config, model_state_dict, optimizer_state_dict, current_epoch, _ = load_ckpt(args.resume)
        model.load_state_dict(model_state_dict)
        if args.eval and is_main:
            logger.info('Using config from checkpoint (training HPs ignored)')
            for k, v in ckpt_config.items():
                if k not in cfg:
                    cfg[k] = v

    model = model.cuda()

    # DDP wrapping (preferred) or DataParallel fallback
    if is_dist:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=False)
    elif torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    use_amp = (not args.disable_amp) and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
    cfg['use_amp'] = use_amp
    cfg['amp_dtype'] = args.amp_dtype

    criterion = get_losses(cfg)
    val_criterion = get_validations(cfg)

    # WandB initialization: rank-0 only
    wandb_run = None
    if is_main and args.wandb_project:
        import wandb
        run_name = args.wandb_run_name if args.wandb_run_name else cfg['model_name']
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity if args.wandb_entity else None,
            name=run_name,
            config=cfg,
        )
        wandb.watch(model, log=None)
        wandb.define_metric("Train_iter/*", step_metric="iter_step")
        wandb.define_metric("*", step_metric="epoch")

    if args.eval:
        if args.resume == '' and is_main:
            logger.info('No trained ckpt load !!!')
        elif args.resume != '':
            raw_model = model.module if hasattr(model, 'module') else model
            if is_main:
                logger.info('Evaluating checkpoint: {} (epoch {})'.format(args.resume, current_epoch))
                with torch.no_grad():
                    if is_msdg:
                        # 1) Source per-domain
                        source_rsums = []
                        for collection in cfg['source_datasets']:
                            if collection in source_val_loaders:
                                vm = validation(collection,
                                                source_val_loaders[collection][0],
                                                source_val_loaders[collection][1],
                                                raw_model, val_criterion, cfg, logger, args.resume)
                                source_rsums.append(vm[4])
                        # 2) Source mean Rsum
                        if source_rsums:
                            mean_rsum = sum(source_rsums) / len(source_rsums)
                            logger.info('==========================================================================================================')
                            logger.info('Source Mean Rsum: {:.1f}  (per-domain: {})'.format(
                                mean_rsum,
                                ', '.join('{}: {:.1f}'.format(d, r) for d, r in zip(cfg['source_datasets'], source_rsums))))
                            logger.info('==========================================================================================================')
                        # 3) Source combined pool Rsum (RW core metric)
                        val_combined_epoch(
                            cfg['source_datasets'], current_epoch,
                            source_val_loaders, raw_model, val_criterion,
                            logger, tb_writer=None, wandb_run=None,
                            wandb_prefix='source_combined', pool_label='SOURCE COMBINED POOL')
                        # 4) Target per-domain (unseen)
                        for collection in cfg['cross_datasets']:
                            validation(collection,
                                       cross_dataloaders[collection][0],
                                       cross_dataloaders[collection][1],
                                       raw_model, val_criterion, cfg, logger, args.resume)
                    else:
                        validation(cfg['collection'], test_context_dataloader, test_query_eval_loader,
                                   raw_model, val_criterion, cfg, logger, args.resume)
        if wandb_run is not None:
            wandb_run.finish()
        if is_dist:
            dist.destroy_process_group()
        exit(0)

    optimizer = get_opts(cfg, model, train_loader)
    if args.resume != '':
        optimizer.load_state_dict(optimizer_state_dict)
    # bfloat16 doesn't need GradScaler (same dynamic range as float32)
    scaler_enabled = use_amp and (amp_dtype == torch.float16)
    scaler = GradScaler('cuda', enabled=scaler_enabled) if _NEW_AMP else GradScaler(enabled=scaler_enabled)

    for epoch in range(current_epoch + 1, cfg['n_epoch']):

        ############## train (all ranks)
        train_loss, train_metric_logs = train_one_epoch(
            epoch, train_loader, model, criterion, cfg, optimizer,
            scaler=scaler, wandb_run=wandb_run, is_main=is_main)

        ############## logging (rank-0 only)
        if is_main:
            if tb_writer is not None:
                tb_writer.add_scalar("Train/loss", train_loss, epoch)
            if wandb_run is not None:
                import wandb
                wandb.log({"Train/loss": train_loss, "epoch": epoch})

            if train_metric_logs:
                _log_scalar(tb_writer, wandb_run, epoch, "Train/clip_reg_loss",
                            train_metric_logs.get('clip_reg_loss'))
                _log_scalar(tb_writer, wandb_run, epoch, "Train/task_specific_vr_loss",
                            train_metric_logs.get('task_specific_vr_loss'))
                _log_scalar(tb_writer, wandb_run, epoch, "Train/clip_aligned_vr_loss",
                            train_metric_logs.get('clip_aligned_vr_loss'))
                _log_scalar(tb_writer, wandb_run, epoch, "Train/mean_clip_aligned_weight",
                            train_metric_logs.get('mean_clip_aligned_weight'))
                _log_scalar(tb_writer, wandb_run, epoch, "Train/std_clip_aligned_weight",
                            train_metric_logs.get('std_clip_aligned_weight'))
                _log_scalar(tb_writer, wandb_run, epoch, "Train/distill_margin_video_loss",
                            train_metric_logs.get('distill_margin_video_loss'))

        ############## val
        if epoch % cfg['val_interval'] != 0:
            if is_dist:
                dist.barrier()
            continue

        should_stop = False
        es = False  # used by the single-criterion path; the leave-one-out path uses should_stop
        if is_main:
            torch.cuda.empty_cache()
            raw_model = model.module if hasattr(model, 'module') else model
            with torch.no_grad():
                if is_msdg:
                    should_stop = _run_msdg_val(
                        epoch, raw_model, val_criterion, cfg, optimizer, logger,
                        source_val_loaders, cross_dataloaders,
                        train_loss, tb_writer, wandb_run)
                else:
                    val_meter, best_val, es = val_one_epoch(
                        cfg['collection'], epoch, context_dataloader, query_eval_loader,
                        raw_model, val_criterion, cfg, optimizer, best_val, train_loss, logger,
                        tb_writer=tb_writer, wandb_run=wandb_run)

                    for i, cross_dataset in enumerate(cfg['cross_datasets']):
                        _, cross_best_val[i], _ = val_one_epoch(
                            cross_dataset, epoch,
                            cross_dataloaders[cross_dataset][0], cross_dataloaders[cross_dataset][1],
                            raw_model, val_criterion, cfg, optimizer,
                            best_val=cross_best_val[i], logger=logger,
                            tb_writer=tb_writer, wandb_run=wandb_run)

        # Broadcast stop / es flag from rank-0 to all ranks
        if is_dist:
            stop_tensor = torch.tensor([int(should_stop), int(es)], dtype=torch.long,
                                       device=torch.cuda.current_device())
            dist.broadcast(stop_tensor, src=0)
            should_stop = bool(stop_tensor[0].item())
            es = bool(stop_tensor[1].item())
            dist.barrier()

        ############## early stop
        if is_msdg:
            # early-stop: source-combined criterion frozen -> stop
            if should_stop:
                if is_main:
                    logger.info('Early Stop !!! (source-combined criterion frozen at epoch {})'.format(epoch))
                break
        else:
            # single-criterion early-stop patience
            if not es:
                es_cnt = 0
            else:
                es_cnt += 1
                if cfg['max_es_cnt'] != -1 and es_cnt > cfg['max_es_cnt']:
                    if is_main:
                        logger.info('Early Stop !!!')
                    break

    if wandb_run is not None:
        wandb_run.finish()

    if is_dist:
        dist.destroy_process_group()

    # Reset msdg_val state for next run in the same process
    _reset_msdg_val_state()


def val_combined_epoch(collection_names, epoch, dataloaders_dict, model, val_criterion,
                       logger, tb_writer=None, wandb_run=None, wandb_prefix='target',
                       pool_label='COMBINED POOL'):
    """Evaluate all listed domains as a single combined retrieval pool.

    `dataloaders_dict[c]` must be indexable as [0]=context_loader, [1]=query_loader
    (works for both list-of-2 and tuple-of-2; cross_dataloaders + source_val_loaders compatible).
    """
    context_loaders = [dataloaders_dict[c][0] for c in collection_names]
    query_loaders   = [dataloaders_dict[c][1] for c in collection_names]

    val_meter, frame_stats = val_criterion.forward_combined(model, context_loaders, query_loaders)

    combined_name = '+'.join(collection_names)
    logger.info('==========================================================================================================')
    logger.info('Dataset: [{}] {}'.format(combined_name, pool_label))
    logger.info('Epoch: {:2d}'.format(epoch))
    logger.info('R@1: {:.1f}'.format(val_meter[0]))
    logger.info('R@5: {:.1f}'.format(val_meter[1]))
    logger.info('R@10: {:.1f}'.format(val_meter[2]))
    logger.info('R@100: {:.1f}'.format(val_meter[3]))
    logger.info('Rsum: {:.1f}'.format(val_meter[4]))
    logger.info('==========================================================================================================')

    if tb_writer is not None:
        tb_writer.add_scalar(f"{wandb_prefix}/combined_Rsum", val_meter[4], epoch)

    if wandb_run is not None:
        import wandb
        prefix = f"{wandb_prefix}/combined"
        log_dict = {
            f"{prefix}/total_Rsum": val_meter[4],
        }
        if frame_stats is not None:
            cs = frame_stats.get('clip_aligned')
            fs = frame_stats.get('task_specific')
            c9f1 = frame_stats.get('fixed_09_01')
            if cs is not None:
                log_dict[f"{prefix}/clip_aligned_Rsum"]  = cs[4]
            if fs is not None:
                log_dict[f"{prefix}/task_specific_Rsum"] = fs[4]
            if c9f1 is not None:
                log_dict[f"{prefix}/fixed_09_01_Rsum"] = c9f1[4]
        log_dict["epoch"] = epoch
        wandb.log(log_dict)

    return val_meter


def _run_msdg_val(epoch, model, val_criterion, cfg, optimizer, logger,
                  source_val_loaders, cross_dataloaders,
                  train_loss, tb_writer, wandb_run):
    """Leave-one-out validation with source-combined early stopping.

    Each epoch computes the per-source Rsum (on each source domain) and the
    source-combined Rsum (retrieval over the union pool of all source
    query/video sets). Model selection and early stopping use the
    source-combined Rsum only, with its own patience counter and frozen flag:
    once frozen, the best checkpoint is not updated on later improvement.

    Unseen (target) per-domain Rsum is logged but NEVER used for model selection.
    """
    state = _run_msdg_val
    patience = cfg.get('patience', 5)

    # --- 1. Per-source eval (3 datasets) ---
    source_rsums = []
    for collection in cfg['source_datasets']:
        val_meter, _, _ = val_one_epoch(
            collection, epoch,
            source_val_loaders[collection][0], source_val_loaders[collection][1],
            model, val_criterion, cfg, optimizer,
            best_val=None, loss_meter=train_loss, logger=logger,
            tb_writer=tb_writer, wandb_run=wandb_run, wandb_prefix='source')
        source_rsums.append(val_meter[4])

    # --- 2. Source mean Rsum ---
    mean_rsum = sum(source_rsums) / len(source_rsums)
    logger.info('==========================================================================================================')
    logger.info('Source Mean Rsum: {:.1f}  (per-domain: {})'.format(
        mean_rsum, ', '.join('{}: {:.1f}'.format(d, r) for d, r in zip(cfg['source_datasets'], source_rsums))))
    if tb_writer is not None:
        tb_writer.add_scalar('source/mean_Rsum', mean_rsum, epoch)
    if wandb_run is not None:
        import wandb
        wandb.log({'val/source_mean/Rsum': mean_rsum, 'epoch': epoch})

    # --- 3. Source combined eval (RW NEW) ---
    combined_meter = val_combined_epoch(
        cfg['source_datasets'], epoch, source_val_loaders, model, val_criterion,
        logger, tb_writer=tb_writer, wandb_run=wandb_run,
        wandb_prefix='source_combined', pool_label='SOURCE COMBINED POOL')
    combined_rsum = combined_meter[4]
    logger.info('Source Combined Rsum: {:.1f}'.format(combined_rsum))

    # --- 4. Early-stop on the source-combined Rsum ---
    if not state.frozen_B:
        if combined_rsum > state.best_combined:
            state.es_cnt_B = 0
            state.best_combined = combined_rsum
            save_ckpt(model, optimizer, cfg,
                      os.path.join(cfg['model_root'], 'best_combined.ckpt'),
                      epoch, [combined_rsum] * 5)
            logger.info('New Best Combined Model !!! combined_Rsum: {:.1f}'.format(combined_rsum))
            state.best_epoch_B = epoch
            state.best_source_per_domain_B = dict(zip(cfg['source_datasets'], source_rsums))
            state.best_source_mean_at_B = mean_rsum
        else:
            state.es_cnt_B += 1
            if state.es_cnt_B > patience:
                state.frozen_B = True
                logger.info('Source Combined Criterion FROZEN at epoch {} (best={:.1f} @ ep {})'.format(
                    epoch, state.best_combined, state.best_epoch_B))

    logger.info('==========================================================================================================')

    # --- 5. Unseen (target) per-domain — reference only, NOT for selection ---
    for collection in cfg['cross_datasets']:
        val_one_epoch(
            collection, epoch,
            cross_dataloaders[collection][0], cross_dataloaders[collection][1],
            model, val_criterion, cfg, optimizer,
            best_val=None, logger=logger,
            tb_writer=tb_writer, wandb_run=wandb_run, wandb_prefix='unseen')

    return state.frozen_B  # True = stop training


def _reset_msdg_val_state():
    s = _run_msdg_val
    s.frozen_A = False
    s.frozen_B = False
    s.es_cnt_A = 0
    s.es_cnt_B = 0
    s.best_source_mean = 0.0
    s.best_combined = 0.0
    s.best_epoch_A = -1
    s.best_epoch_B = -1
    s.best_source_per_domain_A = {}
    s.best_source_per_domain_B = {}
    s.best_combined_at_A = 0.0
    s.best_source_mean_at_B = 0.0


_reset_msdg_val_state()


def _backup_src(src_dir: str, dst_zip: str) -> None:
    """Zip the src directory into dst_zip for reproducibility."""
    import zipfile
    with zipfile.ZipFile(dst_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', 'wandb')]
            for file in files:
                if file.endswith('.pyc'):
                    continue
                abs_path = os.path.join(root, file)
                arcname = os.path.relpath(abs_path, os.path.dirname(src_dir))
                zf.write(abs_path, arcname)


def _log_scalar(tb_writer, wandb_run, step, key, value):
    """Log a scalar value to TensorBoard and optionally WandB."""
    if value is None:
        return
    if tb_writer is not None:
        tb_writer.add_scalar(key, value, step)
    if wandb_run is not None:
        import wandb
        wandb.log({key: value, "epoch": step})


if __name__ == '__main__':
    main()
