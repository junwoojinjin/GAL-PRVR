import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from Models.gal.model_components import clip_nce


@dataclass
class ModelOutputs:
    clip_aligned_scores: torch.Tensor
    clip_aligned_scores_unnorm: torch.Tensor
    label_dict: dict
    task_specific_scores: torch.Tensor
    task_specific_scores_unnorm: torch.Tensor
    video_query: torch.Tensor
    total_sim: torch.Tensor
    clip_raw_feat: torch.Tensor
    vid_mask: torch.Tensor
    vid_proposal_feat: torch.Tensor
    vid_score_weights: torch.Tensor
    query_anchor_raw: torch.Tensor = None
    pos_matched_task_feats: torch.Tensor = None
    pos_matched_clip_feats: torch.Tensor = None
    query_labels: list = None
    raw_query_token: torch.Tensor = None      # (Q, D) raw CLIP text EOS (before end_query_input_proj)
    query_anchor: torch.Tensor = None          # (Q, D) projected query anchor (with gradient)


def masked_video_cossim_loss(src_feat, tgt_feat, mask, eps=1e-6):
    """
    Cosine similarity loss between src and tgt over valid (masked) positions.
    src_feat, tgt_feat: (B, L, C)
    mask: (B, L), 1 for valid positions
    """
    assert src_feat.shape == tgt_feat.shape
    assert mask.shape[:2] == src_feat.shape[:2]

    src_norm = F.normalize(src_feat, p=2, dim=-1, eps=eps)
    with torch.no_grad():
        tgt_norm = F.normalize(tgt_feat, p=2, dim=-1, eps=eps)

    if mask.dtype not in (torch.float32, torch.float64):
        mask_f = mask.float()
    else:
        mask_f = mask
    mask_f = mask_f.unsqueeze(-1)  # (B, L, 1)

    cos_sim = (src_norm * tgt_norm).sum(dim=-1)  # (B, L)
    cos_sim = cos_sim * mask_f.squeeze(-1)

    valid_tokens = mask_f.sum()
    if valid_tokens.item() == 0:
        return torch.zeros((), device=src_feat.device, dtype=src_feat.dtype)

    return (1.0 - cos_sim).sum() / (valid_tokens + 1e-8)


def _select_topk_text_pairs(raw_text_feats, label_tensor, top_k):
    """Return (topk_idx, d_text_topk) for distillation losses.
    Excludes self and same-video pairs from candidate pool.
    """
    with torch.no_grad():
        T = F.normalize(raw_text_feats, dim=-1)
        sim_T = T @ T.t()
        sim_T.fill_diagonal_(-2.0)
        same_vid = (label_tensor.unsqueeze(0) == label_tensor.unsqueeze(1))
        sim_T.masked_fill_(same_vid, -2.0)
        topk_vals, topk_idx = sim_T.topk(top_k, dim=-1)
        d_text_topk = 1.0 - topk_vals
    return topk_idx, d_text_topk


def text_relation_margin_distill(student_feats, raw_text_feats, label_tensor,
                                 top_k=8, margin=0.0):
    """One-sided soft upper bound.
    d_video(i,j) <= d_text(i,j) + margin  -> squared hinge.
    """
    Q = student_feats.size(0)
    if Q <= top_k + 1:
        return torch.zeros((), device=student_feats.device, dtype=student_feats.dtype)

    topk_idx, d_text_topk = _select_topk_text_pairs(raw_text_feats, label_tensor, top_k)

    V = F.normalize(student_feats, dim=-1)
    sim_V = V @ V.t()
    sim_V_topk = sim_V.gather(1, topk_idx)
    d_video_topk = 1.0 - sim_V_topk

    excess = F.relu(d_video_topk - d_text_topk - margin)
    return (excess ** 2).mean()


class GMM2Loss(nn.Module):
    def __init__(self, cfg):
        super(GMM2Loss, self).__init__()
        self.cfg = cfg
        self.clip_aligned_nce_criterion = clip_nce(reduction='mean')
        self.task_specific_nce_criterion = clip_nce(reduction='mean')
        self.logged_metrics = {}

    def forward(self, model_outputs: ModelOutputs, batch: dict):
        self.logged_metrics = {}
        query_labels = model_outputs.query_labels  # offset global labels (for indexing the score matrix)
        local_labels = batch['text_labels']        # local labels (for indexing the batch dict)

        clip_aligned_scores = model_outputs.clip_aligned_scores
        clip_aligned_scores_ = model_outputs.clip_aligned_scores_unnorm
        label_dict = model_outputs.label_dict
        task_specific_scores = model_outputs.task_specific_scores
        task_specific_scores_ = model_outputs.task_specific_scores_unnorm
        query = model_outputs.video_query
        ot_loss = model_outputs.total_sim
        CLIP_feat = model_outputs.clip_raw_feat
        vid_mask = model_outputs.vid_mask
        video_proposal_feat = model_outputs.vid_proposal_feat
        score_weights = model_outputs.vid_score_weights

        if score_weights is not None:
            score_weights = score_weights.view(score_weights.shape[0], 1)

        # Per-sample risk weights: re-weight the two streams by which one finds each query harder.
        with torch.no_grad():
            clip_aligned_nce_vec = self.clip_aligned_nce_criterion(
                query_labels, label_dict, clip_aligned_scores_, return_per_sample=True)
            task_specific_nce_vec = self.task_specific_nce_criterion(
                query_labels, label_dict, task_specific_scores_, return_per_sample=True)
            loss_diff_vec = task_specific_nce_vec.detach() - clip_aligned_nce_vec.detach()
        clip_aligned_loss_weights = torch.sigmoid(loss_diff_vec / self.cfg['risk_temperature']).clamp_min(1e-6)
        task_specific_loss_weights = torch.sigmoid(-loss_diff_vec / self.cfg['risk_temperature']).clamp_min(1e-6)

        # Clip-aligned stream losses
        _, clip_aligned_trip_vec = self.get_clip_triplet_loss(
            clip_aligned_scores, query_labels, return_per_sample=True)
        clip_aligned_nce_loss = self.cfg['loss_factor'][0] * self.clip_aligned_nce_criterion(
            query_labels, label_dict, clip_aligned_scores_,
            sample_weights=clip_aligned_loss_weights)
        clip_aligned_trip_loss = (torch.sum(clip_aligned_loss_weights * clip_aligned_trip_vec)
                                  / clip_aligned_loss_weights.sum().clamp_min(1e-6))

        # Task-specific stream losses
        task_specific_nce_loss = self.cfg['loss_factor'][1] * self.task_specific_nce_criterion(
            query_labels, label_dict, task_specific_scores_, sample_weights=task_specific_loss_weights)
        _, task_specific_trip_vec = self.get_clip_triplet_loss(
            task_specific_scores, query_labels, return_per_sample=True)
        task_specific_trip_loss = (torch.sum(task_specific_loss_weights * task_specific_trip_vec)
                                   / task_specific_loss_weights.sum().clamp_min(1e-6))

        # CLIP regularization loss
        CLIP_regularization_factor = self.cfg.get('CLIP_regularization_factor', 1.0)
        clip_reg_loss = 0.0
        if CLIP_regularization_factor > 0:
            clip_reg_loss = masked_video_cossim_loss(video_proposal_feat, CLIP_feat, vid_mask)

        task_specific_vr_loss = task_specific_nce_loss + task_specific_trip_loss
        clip_aligned_vr_loss = clip_aligned_nce_loss + clip_aligned_trip_loss

        # Query-side regularization: keep query_anchor close to raw CLIP text token
        query_reg_loss = 0.0
        if CLIP_regularization_factor > 0 and model_outputs.query_anchor is not None and model_outputs.raw_query_token is not None:
            qa_norm = F.normalize(model_outputs.query_anchor, p=2, dim=-1)
            with torch.no_grad():
                rq_norm = F.normalize(model_outputs.raw_query_token, p=2, dim=-1)
            query_reg_loss = (1.0 - (qa_norm * rq_norm).sum(dim=-1)).mean()

        # Cross-modal relational distillation: distill frozen CLIP text (teacher) inter-query
        # relational structure into the task-video student via a top-K margin objective.
        lambda_margin_video = self.cfg.get('lambda_distill_margin_video', 0.5)
        top_k_ratio         = self.cfg.get('top_k_ratio_text_distill', 0.4)
        margin_distill      = self.cfg.get('margin_text_distill', 0.05)

        distill_margin_video_loss = 0.0
        teacher_ok = model_outputs.raw_query_token is not None

        if lambda_margin_video > 0 and teacher_ok:
            teacher = model_outputs.raw_query_token
            video_student = model_outputs.pos_matched_task_feats
            if video_student is not None:
                Q_runtime = video_student.size(0)
                K_runtime = max(1, min(int(Q_runtime * top_k_ratio), Q_runtime - 1))
                if torch.is_tensor(query_labels):
                    label_tensor_distill = query_labels.long().to(clip_aligned_scores.device)
                else:
                    label_tensor_distill = torch.as_tensor(
                        query_labels, dtype=torch.long, device=clip_aligned_scores.device)
                distill_margin_video_loss = text_relation_margin_distill(
                    video_student, teacher, label_tensor_distill,
                    top_k=K_runtime, margin=margin_distill)

        total_loss = (task_specific_vr_loss + clip_aligned_vr_loss
                      + CLIP_regularization_factor * clip_reg_loss
                      + CLIP_regularization_factor * query_reg_loss
                      + lambda_margin_video * distill_margin_video_loss
                      )

        def _safe_item(value):
            if torch.is_tensor(value):
                return value.detach().item()
            return float(value)

        loss_diff_sigmoid = torch.sigmoid(loss_diff_vec / self.cfg['risk_temperature'])
        self.logged_metrics = {
            'task_specific_vr_loss': _safe_item(task_specific_vr_loss),
            'clip_aligned_vr_loss': _safe_item(clip_aligned_vr_loss),
            'mean_clip_aligned_weight': _safe_item(loss_diff_sigmoid.mean()),
            'std_clip_aligned_weight': _safe_item(loss_diff_sigmoid.std()),
            'clip_reg_loss': _safe_item(clip_reg_loss),
            'query_reg_loss': _safe_item(query_reg_loss),
            'distill_margin_video_loss': _safe_item(distill_margin_video_loss),
        }

        return total_loss

    def get_clip_triplet_loss(self, query_context_scores, labels, return_per_sample=False):
        v2t_scores = query_context_scores.t()   # (V, T)
        t2v_scores = query_context_scores       # (T, V)

        if isinstance(labels, torch.Tensor):
            labels_tensor = labels.long().to(query_context_scores.device)
            labels_np = labels_tensor.detach().cpu().numpy()
        else:
            labels_np = np.array(labels)
            labels_tensor = torch.as_tensor(labels_np, dtype=torch.long,
                                            device=query_context_scores.device)

        v2t_loss_vec = torch.zeros(v2t_scores.shape[0], device=query_context_scores.device)
        for i in range(v2t_scores.shape[0]):
            pos_indices = np.where(labels_np == i)[0]
            if len(pos_indices) == 0:
                continue
            pos_pair_scores = torch.mean(v2t_scores[i][pos_indices])

            neg_indices = np.where(labels_np != i)[0]

            neg_pair_scores, _ = torch.sort(v2t_scores[i][neg_indices], descending=True)
            if self.cfg['use_hard_negative']:
                sample_neg_pair_scores = neg_pair_scores[0]
            else:
                v2t_sample_max_idx = neg_pair_scores.shape[0]
                sample_neg_pair_scores = neg_pair_scores[
                    torch.randint(0, v2t_sample_max_idx, size=(1,)).to(v2t_scores.device)
                ]
            curr_loss = (self.cfg['margin'] + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
            v2t_loss_vec[i] = curr_loss

        text_indices = torch.arange(t2v_scores.shape[0], device=t2v_scores.device)
        t2v_pos_scores = t2v_scores[text_indices, labels_tensor]

        mask_score = t2v_scores.detach().clone()
        mask_score[text_indices, labels_tensor] = 999

        _, sorted_scores_indices = torch.sort(mask_score, descending=True, dim=1)

        t2v_sample_max_idx = min(1 + self.cfg['hard_pool_size'], t2v_scores.shape[1]) \
            if self.cfg['use_hard_negative'] else t2v_scores.shape[1]
        rand_idx = torch.randint(1, t2v_sample_max_idx, size=(t2v_scores.shape[0],),
                          device=t2v_scores.device)

        sample_indices = sorted_scores_indices[text_indices, rand_idx]

        t2v_neg_scores = t2v_scores[text_indices, sample_indices]
        t2v_loss_vec = (self.cfg['margin'] + t2v_neg_scores - t2v_pos_scores).clamp(min=0)

        t2v_loss = t2v_loss_vec.sum() / max(len(t2v_scores), 1)
        v2t_loss = v2t_loss_vec.sum() / max(len(v2t_scores), 1)
        total_loss = t2v_loss + v2t_loss

        if return_per_sample:
            counts = torch.bincount(labels_tensor, minlength=v2t_scores.shape[0]).clamp_min(1)
            v2t_loss_per_query = v2t_loss_vec[labels_tensor] / counts[labels_tensor]
            per_query_loss = t2v_loss_vec + v2t_loss_per_query
            return total_loss, per_query_loss

        return total_loss

