import itertools
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from Utils.utils import gpu


def get_gt(video_metas, query_metas):
    """Build ground truth mappings for retrieval evaluation."""
    v2t_gt = []
    for vid_id in video_metas:
        v2t_gt.append([
            i for i, query_id in enumerate(query_metas)
            if query_id.split('#', 1)[0] == vid_id
        ])

    t2v_gt = defaultdict(list)
    for i, t_gts in enumerate(v2t_gt):
        for t_gt in t_gts:
            t2v_gt[t_gt].append(i)

    return v2t_gt, dict(t2v_gt)


def eval_q2m(scores, q2m_gts):
    """Evaluate query-to-media retrieval ranking."""
    n_q, n_m = scores.shape
    gt_ranks = torch.zeros(n_q, dtype=torch.int32, device=scores.device)

    for i in range(n_q):
        sorted_idxs = torch.argsort(scores[i])
        rank = n_m + 1
        for k in q2m_gts[i]:
            tmp = (torch.where(sorted_idxs == k)[0][0] + 1).item()
            if tmp < rank:
                rank = tmp
        gt_ranks[i] = rank

    r1   = 100.0 * (gt_ranks <= 1).sum().item()   / n_q
    r5   = 100.0 * (gt_ranks <= 5).sum().item()   / n_q
    r10  = 100.0 * (gt_ranks <= 10).sum().item()  / n_q
    r100 = 100.0 * (gt_ranks <= 100).sum().item() / n_q

    return r1, r5, r10, r100


def _cat_variable_length(tensor_list):
    """Concatenate tensors with potentially different sequence lengths by zero-padding."""
    if not tensor_list:
        return None

    seq_lengths = [e.shape[1] for e in tensor_list]
    batch_sizes = [e.shape[0] for e in tensor_list]
    max_seq_l = max(seq_lengths)
    total_b = sum(batch_sizes)
    cumsum = [0] + list(np.cumsum(batch_sizes))

    if tensor_list[0].dim() == 3:
        hsz = tensor_list[0].shape[2]
        res = tensor_list[0].new_zeros(total_b, max_seq_l, hsz)
    elif tensor_list[0].dim() == 2:
        res = tensor_list[0].new_zeros(total_b, max_seq_l)
    else:
        raise ValueError(f"Only 2D/3D tensors supported, got {tensor_list[0].dim()}D")

    for i, e in enumerate(tensor_list):
        res[cumsum[i]:cumsum[i + 1], :seq_lengths[i]] = e
    return res


def _merge_context_infos(infos):
    """Merge per-domain context_info dicts into one combined retrieval pool.

    Each domain's encoded video features are concatenated along the batch dim,
    zero-padding to the longest sequence length across domains.
    """
    merged_metas = []
    proposal_list, feat_list, mask_list, fim_list, fl_list = [], [], [], [], []
    for info in infos:
        merged_metas.extend(info['video_metas'])
        proposal_list.append(info['video_proposal_feat'])
        feat_list.append(info['video_feat'])
        mask_list.append(info['video_mask'])
        if info.get('frame_index_map') is not None:
            fim_list.append(info['frame_index_map'])
        if info.get('frame_lengths') is not None:
            fl_list.append(info['frame_lengths'])
    return {
        'video_metas':        merged_metas,
        'video_proposal_feat': _cat_variable_length(proposal_list),
        'video_feat':          _cat_variable_length(feat_list),
        'video_mask':          _cat_variable_length(mask_list),
        'frame_index_map':     _cat_variable_length(fim_list) if fim_list else None,
        'frame_lengths':       torch.cat(fl_list) if fl_list else None,
    }


class validations(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, model, context_dataloader, query_eval_loader):
        model.eval()

        context_info = self.compute_context_info(model, context_dataloader)
        score_sum, score_clip_aligned, score_task_specific, query_metas, frame_stats = self.compute_query2ctx_info(
            model, query_eval_loader, context_info)
        video_metas = context_info['video_metas']

        v2t_gt, t2v_gt = get_gt(video_metas, query_metas)

        clip_aligned_r1, clip_aligned_r5, clip_aligned_r10, clip_aligned_r100 = eval_q2m(-1 * score_clip_aligned, t2v_gt)
        clip_aligned_rsum = clip_aligned_r1 + clip_aligned_r5 + clip_aligned_r10 + clip_aligned_r100
        print(f"Clip-Aligned  - T2V: R@1:{clip_aligned_r1:.2f} R@5:{clip_aligned_r5:.2f} R@10:{clip_aligned_r10:.2f} R@100:{clip_aligned_r100:.2f} RSUM:{clip_aligned_rsum:.2f}")

        task_specific_r1, task_specific_r5, task_specific_r10, task_specific_r100 = eval_q2m(-1 * score_task_specific, t2v_gt)
        task_specific_rsum = task_specific_r1 + task_specific_r5 + task_specific_r10 + task_specific_r100
        print(f"Task-Specific - T2V: R@1:{task_specific_r1:.2f} R@5:{task_specific_r5:.2f} R@10:{task_specific_r10:.2f} R@100:{task_specific_r100:.2f} RSUM:{task_specific_rsum:.2f}")

        t2v_r1, t2v_r5, t2v_r10, t2v_r100 = eval_q2m(-1 * score_sum, t2v_gt)
        t2v_rsum = t2v_r1 + t2v_r5 + t2v_r10 + t2v_r100

        frame_stats['clip_aligned'] = [clip_aligned_r1, clip_aligned_r5, clip_aligned_r10, clip_aligned_r100, clip_aligned_rsum]
        frame_stats['task_specific'] = [task_specific_r1, task_specific_r5, task_specific_r10, task_specific_r100, task_specific_rsum]

        score_fixed = 0.9 * score_clip_aligned + 0.1 * score_task_specific
        fixed_r1, fixed_r5, fixed_r10, fixed_r100 = eval_q2m(-1 * score_fixed, t2v_gt)
        fixed_rsum = fixed_r1 + fixed_r5 + fixed_r10 + fixed_r100
        print(f"Fixed(0.9/0.1) - T2V: R@1:{fixed_r1:.2f} R@5:{fixed_r5:.2f} R@10:{fixed_r10:.2f} R@100:{fixed_r100:.2f} RSUM:{fixed_rsum:.2f}")
        frame_stats['fixed_09_01'] = [fixed_r1, fixed_r5, fixed_r10, fixed_r100, fixed_rsum]

        return [t2v_r1, t2v_r5, t2v_r10, t2v_r100, t2v_rsum], frame_stats

    def forward_combined(self, model, context_dataloaders, query_dataloaders):
        """Evaluate all queries against a combined multi-domain video pool.

        Encodes each domain's videos separately, merges into one pool, then
        evaluates every query against the full combined pool. R@k drops as the
        pool grows — this is intentional and reflects real cross-domain difficulty.

        Args:
            context_dataloaders: list of DataLoader, one per domain (video features)
            query_dataloaders:   list of DataLoader, one per domain (text queries)
        """
        model.eval()

        context_infos = [self.compute_context_info(model, dl) for dl in context_dataloaders]
        combined_ctx = _merge_context_infos(context_infos)
        del context_infos  # per-domain tensors no longer needed after merge
        torch.cuda.empty_cache()

        chained_queries = itertools.chain(*query_dataloaders)
        score_sum, score_clip_aligned, score_task_specific, query_metas, frame_stats = \
            self.compute_query2ctx_info(model, chained_queries, combined_ctx)

        v2t_gt, t2v_gt = get_gt(combined_ctx['video_metas'], query_metas)

        clip_aligned_r1, clip_aligned_r5, clip_aligned_r10, clip_aligned_r100 = eval_q2m(-1 * score_clip_aligned, t2v_gt)
        clip_aligned_rsum = clip_aligned_r1 + clip_aligned_r5 + clip_aligned_r10 + clip_aligned_r100
        print(f"[Combined] Clip-Aligned  - T2V: R@1:{clip_aligned_r1:.2f} R@5:{clip_aligned_r5:.2f} R@10:{clip_aligned_r10:.2f} R@100:{clip_aligned_r100:.2f} RSUM:{clip_aligned_rsum:.2f}")

        task_specific_r1, task_specific_r5, task_specific_r10, task_specific_r100 = eval_q2m(-1 * score_task_specific, t2v_gt)
        task_specific_rsum = task_specific_r1 + task_specific_r5 + task_specific_r10 + task_specific_r100
        print(f"[Combined] Task-Specific - T2V: R@1:{task_specific_r1:.2f} R@5:{task_specific_r5:.2f} R@10:{task_specific_r10:.2f} R@100:{task_specific_r100:.2f} RSUM:{task_specific_rsum:.2f}")

        t2v_r1, t2v_r5, t2v_r10, t2v_r100 = eval_q2m(-1 * score_sum, t2v_gt)
        t2v_rsum = t2v_r1 + t2v_r5 + t2v_r10 + t2v_r100

        frame_stats['clip_aligned']  = [clip_aligned_r1,  clip_aligned_r5,  clip_aligned_r10,  clip_aligned_r100,  clip_aligned_rsum]
        frame_stats['task_specific'] = [task_specific_r1, task_specific_r5, task_specific_r10, task_specific_r100, task_specific_rsum]

        score_fixed = 0.9 * score_clip_aligned + 0.1 * score_task_specific
        fixed_r1, fixed_r5, fixed_r10, fixed_r100 = eval_q2m(-1 * score_fixed, t2v_gt)
        fixed_rsum = fixed_r1 + fixed_r5 + fixed_r10 + fixed_r100
        print(f"[Combined] Fixed(0.9/0.1) - T2V: R@1:{fixed_r1:.2f} R@5:{fixed_r5:.2f} R@10:{fixed_r10:.2f} R@100:{fixed_r100:.2f} RSUM:{fixed_rsum:.2f}")
        frame_stats['fixed_09_01'] = [fixed_r1, fixed_r5, fixed_r10, fixed_r100, fixed_rsum]

        return [t2v_r1, t2v_r5, t2v_r10, t2v_r100, t2v_rsum], frame_stats

    def compute_query2ctx_info(self, model, query_eval_loader, ctx_info):
        query_metas = []
        score_sum_list, score_clip_aligned_list, score_task_specific_list = [], [], []
        frame_hit_count = 0
        frame_total = 0
        score_weight_list = []

        video_id_to_index = {vid_id: idx for idx, vid_id in enumerate(ctx_info['video_metas'])}
        frame_index_map = ctx_info.get('frame_index_map')
        frame_mask = ctx_info.get('video_mask')
        frame_lengths = ctx_info.get('frame_lengths')

        for batch in tqdm(query_eval_loader, desc="Computing query embeddings"):
            batch = gpu(batch)
            # collate_text_val: (feat, mask, idxs, cap_ids, timestamp_frames, timestamp_secs)
            query_metas.extend(batch[3])
            query_feat = batch[0]
            query_mask = batch[1]
            timestamp_frames = batch[4].detach().cpu()

            (_clip_aligned_scores, _task_specific_scores,
             clip_aligned_max_indices, task_specific_max_indices,
             score_weights) = model.get_pred_from_raw_query(
                query_feat, query_mask, None,
                ctx_info["video_proposal_feat"], ctx_info["video_feat"], ctx_info["video_mask"],
                return_indices=True)

            _score_sum = score_weights * _clip_aligned_scores + (1.0 - score_weights) * _task_specific_scores
            score_sum_list.append(_score_sum)
            score_clip_aligned_list.append(_clip_aligned_scores)
            score_task_specific_list.append(_task_specific_scores)

            if score_weights is not None:
                score_weight_list.append(score_weights.detach().cpu())

            # Frame-level hit rate computation
            if frame_index_map is not None and task_specific_max_indices is not None:
                task_specific_max_cpu = task_specific_max_indices.detach().cpu()
                for q_idx, q_meta in enumerate(batch[3]):
                    ts_entry = timestamp_frames[q_idx]
                    start_frame = int(ts_entry[0].item())
                    end_frame = int(ts_entry[1].item())
                    if start_frame < 0 or end_frame < start_frame:
                        continue
                    video_id = q_meta.split('#', 1)[0]
                    vid_idx = video_id_to_index.get(video_id)
                    if vid_idx is None or vid_idx >= task_specific_max_cpu.shape[1]:
                        continue
                    chosen_idx = int(task_specific_max_cpu[q_idx, vid_idx].item())
                    if frame_mask is not None and chosen_idx >= int(frame_mask[vid_idx].sum().item()):
                        continue
                    if frame_lengths is not None and chosen_idx >= int(frame_lengths[vid_idx].item()):
                        continue
                    frame_total += 1
                    span = frame_index_map[vid_idx, chosen_idx].detach().cpu()
                    span_start = int(span[0].item())
                    span_end = max(span_start, int(span[1].item()) - 1)
                    if span_start <= end_frame and span_end >= start_frame:
                        frame_hit_count += 1

        score_sum = torch.cat(score_sum_list, dim=0)
        score_clip_aligned = torch.cat(score_clip_aligned_list, dim=0)
        score_task_specific = torch.cat(score_task_specific_list, dim=0)

        frame_prob = frame_hit_count / frame_total if frame_total > 0 else None
        score_weight_stats = None
        if score_weight_list:
            stacked = torch.cat(score_weight_list, dim=0).view(-1)
            score_weight_stats = {
                'mean': stacked.mean().item(),
                'std': stacked.std(unbiased=False).item() if stacked.numel() > 1 else 0.0,
            }

        frame_stats = {
            'frame': {'hits': frame_hit_count, 'total': frame_total, 'probability': frame_prob},
            'score_weights': score_weight_stats,
        }

        return score_sum, score_clip_aligned, score_task_specific, query_metas, frame_stats

    def compute_context_info(self, model, context_dataloader):
        metas = []
        vid_proposal_feat_list, frame_feat_list, frame_mask_list = [], [], []
        frame_index_maps, frame_lengths_list = [], []

        for batch in tqdm(context_dataloader, desc="Computing video embeddings"):
            batch = gpu(batch)
            # collate_frame_val: (clip, frame, mask, frame_index_map, frame_lengths, idxs, video_ids)
            metas.extend(batch[-1])
            clip_video_feat_ = batch[0]
            frame_video_feat_ = batch[1]
            frame_mask_ = batch[2]
            frame_index_map_ = batch[3]
            frame_lengths_ = batch[4]

            _frame_feat, _video_proposal_feat, _ = model.encode_context(
                clip_video_feat_, frame_video_feat_, frame_mask_)

            frame_feat_list.append(_frame_feat)
            frame_mask_list.append(frame_mask_)
            frame_index_maps.append(frame_index_map_.cpu())
            frame_lengths_list.append(frame_lengths_.cpu())
            vid_proposal_feat_list.append(_video_proposal_feat)

        return dict(
            video_metas=metas,
            video_proposal_feat=_cat_variable_length(vid_proposal_feat_list),
            video_feat=_cat_variable_length(frame_feat_list),
            video_mask=_cat_variable_length(frame_mask_list),
            frame_index_map=_cat_variable_length(frame_index_maps),
            frame_lengths=torch.cat(frame_lengths_list) if frame_lengths_list else None,
        )
