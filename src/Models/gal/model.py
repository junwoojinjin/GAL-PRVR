import copy
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import numpy as np
from easydict import EasyDict as edict
from Models.gal.model_components import BertAttention, LinearLayer, \
                                            TrainablePositionalEncoding, DyGMMBlock
from Losses.loss import ModelOutputs

from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Distributed gather utilities (no-op when world_size == 1)
# ---------------------------------------------------------------------------

class GatherLayer(torch.autograd.Function):
    """All-gather tensors from all GPUs; gradient flows only to the local partition."""
    @staticmethod
    def forward(ctx, tensor):
        ctx.save_for_backward(tensor)
        gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        tensor, = ctx.saved_tensors
        rank = dist.get_rank()
        n = tensor.shape[0]
        return grad_output[rank * n : (rank + 1) * n].contiguous()


def all_gather_with_grad(tensor):
    """All-gather with gradient flowing back to the local rank."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return GatherLayer.apply(tensor)


def all_gather_no_grad(tensor):
    """All-gather without gradient (for masks / index tensors)."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


# ---------------------------------------------------------------------------
# Variable-length gather (for query features where Q differs across ranks)
# ---------------------------------------------------------------------------

def _exchange_sizes(local_n, device):
    """All-gather local sizes and return list of ints + max."""
    world_size = dist.get_world_size()
    local_size = torch.tensor([local_n], device=device, dtype=torch.long)
    all_sizes = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)
    all_sizes = [s.item() for s in all_sizes]
    return all_sizes, max(all_sizes)


def _pad_and_gather(tensor, all_sizes, max_n):
    """Pad tensor to max_n, all_gather, trim padding, concatenate."""
    local_n = tensor.shape[0]
    if local_n < max_n:
        pad = torch.zeros(max_n - local_n, *tensor.shape[1:],
                          device=tensor.device, dtype=tensor.dtype)
        padded = torch.cat([tensor, pad], dim=0)
    else:
        padded = tensor
    gathered = [torch.zeros_like(padded) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, padded.contiguous())
    return torch.cat([g[:s] for g, s in zip(gathered, all_sizes)], dim=0)


class GatherVarLenLayer(torch.autograd.Function):
    """All-gather variable-length tensors; gradient flows to local partition."""
    @staticmethod
    def forward(ctx, tensor, all_sizes_tensor):
        all_sizes = all_sizes_tensor.tolist()
        max_n = max(all_sizes)
        result = _pad_and_gather(tensor, all_sizes, max_n)
        ctx.all_sizes = all_sizes
        ctx.rank = dist.get_rank()
        return result

    @staticmethod
    def backward(ctx, grad_output):
        offset = sum(ctx.all_sizes[:ctx.rank])
        local_n = ctx.all_sizes[ctx.rank]
        return grad_output[offset : offset + local_n].contiguous(), None


def all_gather_varlen_with_grad(tensor):
    """All-gather variable-length tensor with gradient (for query features)."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    all_sizes, _ = _exchange_sizes(tensor.shape[0], tensor.device)
    all_sizes_t = torch.tensor(all_sizes, device=tensor.device, dtype=torch.long)
    return GatherVarLenLayer.apply(tensor, all_sizes_t)


def all_gather_varlen_no_grad(tensor):
    """All-gather variable-length tensor without gradient."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    all_sizes, max_n = _exchange_sizes(tensor.shape[0], tensor.device)
    return _pad_and_gather(tensor, all_sizes, max_n)


def _gather_labels_with_offset(labels, rank, local_B, device):
    """Shift local video labels by rank*local_B and all_gather across ranks."""
    offset = rank * local_B
    if isinstance(labels, torch.Tensor):
        t = labels.long().to(device) + offset
    else:
        t = torch.tensor([l + offset for l in labels], dtype=torch.long, device=device)
    gathered = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t.contiguous())
    return torch.cat(gathered).tolist()


def _gather_labels_varlen_with_offset(labels, rank, local_B, device):
    """Variable-length label gather with rank-based video offset."""
    offset = rank * local_B
    if isinstance(labels, torch.Tensor):
        t = labels.long().to(device) + offset
    else:
        t = torch.tensor([l + offset for l in labels], dtype=torch.long, device=device)
    gathered = all_gather_varlen_no_grad(t)
    return gathered.tolist()


# ---------------------------------------------------------------------------

class GAL_Net(nn.Module):
    def __init__(self, config):
        super(GAL_Net, self).__init__()
        self.config = config
        ugr = getattr(config, 'use_gated_residual', True)

        self.query_input_proj = LinearLayer(config.query_input_size, config.hidden_size, layer_norm=True,
                                            dropout=config.input_drop, relu=True, use_gated_residual=ugr)

        self.end_query_input_proj = LinearLayer(config.query_input_size, config.hidden_size, layer_norm=True,
                                            dropout=config.input_drop, relu=True, use_gated_residual=ugr)

        self.query_encoder = BertAttention(edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size,
                                                 hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads,
                                                 attention_probs_dropout_prob=config.drop, is_gated=True, use_gated_residual=ugr))

        self.clip_aligned_input_proj = LinearLayer(config.visual_input_size, config.hidden_size, layer_norm=True,
                                            dropout=config.input_drop, relu=True, use_gated_residual=ugr)
        self.clip_aligned_encoder = DyGMMBlock(edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size,
                                                 hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads,
                                                 attention_probs_dropout_prob=config.drop, frame_len=128, sft_factor=config.sft_factor, is_gated=True, use_gated_residual=ugr))

        self.task_specific_input_proj = LinearLayer(config.visual_input_size, config.hidden_size, layer_norm=True,
                                             dropout=config.input_drop, relu=True, use_gated_residual=ugr)
        self.task_specific_encoder = DyGMMBlock(edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size,
                                                 hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads,
                                                 attention_probs_dropout_prob=config.drop, frame_len=128, sft_factor=config.sft_factor, is_gated=True, use_gated_residual=ugr))

        self.modular_vector_mapping = nn.Linear(config.hidden_size, out_features=1, bias=False)

        self.clip_aligned_weight_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.task_specific_weight_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        # Score fusion between the two branches uses a fixed weight
        # cfg['fixed_score_weight'] (default 0.6); no learned fusion module.

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize the weights."""

        def re_init(module):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
            elif isinstance(module, nn.Conv1d):
                module.reset_parameters()
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

        self.apply(re_init)

    def set_hard_negative(self, use_hard_negative, hard_pool_size):
        """use_hard_negative: bool; hard_pool_size: int"""
        self.config.use_hard_negative = use_hard_negative
        self.config.hard_pool_size = hard_pool_size

    @staticmethod
    def _get_pos_matched_feat(query_repr, video_feats, labels, vid_mask=None):
        """Extract max-sim frame feature from each query's positive video.
        Args:
            query_repr: (Q, D)
            video_feats: (B, L, D) — local, pre-DDP
            labels: List[int] length Q, values 0..B-1 (local indices)
            vid_mask: (B, L) or None
        Returns: (Q, D)
        """
        Q = query_repr.size(0)
        device = query_repr.device
        label_idx = torch.as_tensor(labels, dtype=torch.long, device=device)
        pos_video = video_feats[label_idx]                          # (Q, L, D)
        q_norm = F.normalize(query_repr, dim=-1)                    # (Q, D)
        v_norm = F.normalize(pos_video, dim=-1)                     # (Q, L, D)
        sim = torch.einsum('qd,qld->ql', q_norm, v_norm)           # (Q, L)
        if vid_mask is not None:
            pos_mask = vid_mask[label_idx]                          # (Q, L)
            sim = sim.masked_fill(pos_mask == 0, -6e4)
        max_idx = sim.argmax(dim=1)                                 # (Q,)
        return pos_video[torch.arange(Q, device=device), max_idx]   # (Q, D)

    def forward(self, batch):
        clip_video_feat = batch['clip_video_features']
        query_feat = batch['text_feat']
        query_mask = batch['text_mask']
        query_labels = batch['text_labels']

        frame_video_feat = batch['frame_video_features']
        frame_video_mask = batch['videos_mask']

        task_specific_feats, vid_proposal_feat, padded_frame_feat = self.encode_context(
            clip_video_feat, frame_video_feat, frame_video_mask)

        # Compute query representations once (before DDP gather)
        video_query = self.encode_query(query_feat, query_mask)
        query_anchor = self.get_last_query_token(query_feat, query_mask)
        raw_query_token = self.get_last_query_token(query_feat, query_mask, use_end_query_proj=False)

        # Pad frame_video_mask to match encoded feature length (128)
        padded_mask = frame_video_mask
        if frame_video_mask.shape[1] != task_specific_feats.shape[1]:
            pad_len = task_specific_feats.shape[1] - frame_video_mask.shape[1]
            padded_mask = F.pad(frame_video_mask, (0, pad_len), value=0)

        # Extract positive-matched frame features (local, before DDP gather)
        pos_matched_task_feats = None
        pos_matched_clip_feats = None
        if self.training:
            pos_matched_task_feats = self._get_pos_matched_feat(
                video_query, task_specific_feats, query_labels, padded_mask)
            pos_matched_clip_feats = self._get_pos_matched_feat(
                query_anchor, vid_proposal_feat, query_labels, padded_mask)

        # Compute score weights (local, before DDP gather)
        vid_score_weights, _ = self.compute_score_weights(query_feat, query_mask)

        # CLIP text EOS feature (detached) for TRD teacher signal
        query_anchor_raw = query_anchor.detach()

        # ── DDP GATHER BLOCK ──
        # Gather ALL features (query + video) before score computation
        # so that score matrix becomes (Q_global, B_global) — identical to 1GPU
        if self.training and dist.is_initialized() and dist.get_world_size() > 1:
            rank = dist.get_rank()
            local_B = frame_video_feat.shape[0]

            # Query-side: variable-length gather (Q differs across ranks)
            video_query = all_gather_varlen_with_grad(video_query)
            query_anchor = all_gather_varlen_with_grad(query_anchor)
            vid_score_weights = all_gather_varlen_with_grad(vid_score_weights)
            if pos_matched_task_feats is not None:
                pos_matched_task_feats = all_gather_varlen_with_grad(pos_matched_task_feats)
            if pos_matched_clip_feats is not None:
                pos_matched_clip_feats = all_gather_varlen_with_grad(pos_matched_clip_feats)
            query_anchor_raw = all_gather_varlen_no_grad(query_anchor_raw)
            raw_query_token = all_gather_varlen_no_grad(raw_query_token)

            # Video-side: fixed-length gather (B same across ranks)
            vid_proposal_feat_g = all_gather_with_grad(vid_proposal_feat)
            task_specific_feats_g = all_gather_with_grad(task_specific_feats)
            padded_mask_g = all_gather_no_grad(padded_mask)

            # Labels: variable-length gather with video offset
            query_labels_global = _gather_labels_varlen_with_offset(
                batch['text_labels'], rank, local_B, video_query.device)
        else:
            vid_proposal_feat_g = vid_proposal_feat
            task_specific_feats_g = task_specific_feats
            padded_mask_g = padded_mask
            query_labels_global = query_labels if isinstance(query_labels, list) else query_labels.tolist()

        # Score computation with global features: (Q_global, B_global)
        clip_aligned_scores = self.get_clip_aligned_scores(
            query_anchor, vid_proposal_feat_g, padded_mask_g)
        task_specific_scores = self.get_clip_aligned_scores(
            video_query, task_specific_feats_g, padded_mask_g)
        clip_aligned_scores_ = self.get_unnormalized_clip_aligned_scores(
            query_anchor, vid_proposal_feat_g, padded_mask_g)
        task_specific_scores_ = self.get_unnormalized_clip_aligned_scores(
            video_query, task_specific_feats_g, padded_mask_g)

        # Build label_dict from global labels — covers all B_global videos
        label_dict = {}
        for index, label in enumerate(query_labels_global):
            label_dict.setdefault(label, []).append(index)

        return ModelOutputs(
            clip_aligned_scores=clip_aligned_scores,        # (Q_global, B_global)
            clip_aligned_scores_unnorm=clip_aligned_scores_, # (Q_global, B_global)
            label_dict=label_dict,
            task_specific_scores=task_specific_scores,       # (Q_global, B_global)
            task_specific_scores_unnorm=task_specific_scores_,
            video_query=video_query,                         # (Q_global, D)
            total_sim=None,
            clip_raw_feat=padded_frame_feat,                 # (B_local, L, D) — for CLIP reg
            vid_mask=padded_mask,                            # (B_local, L) — for CLIP reg
            vid_proposal_feat=vid_proposal_feat,             # (B_local, L, D) — for CLIP reg
            vid_score_weights=vid_score_weights,             # (Q_global, 1)
            query_anchor_raw=query_anchor_raw,               # (Q_global, D)
            pos_matched_task_feats=pos_matched_task_feats,   # (Q_global, D)
            pos_matched_clip_feats=pos_matched_clip_feats,   # (Q_global, D)
            query_labels=query_labels_global,                # list, len=Q_global
            raw_query_token=raw_query_token,                 # (Q_global, D) raw CLIP text EOS
            query_anchor=query_anchor,                       # (Q_global, D) with gradient
        )

    def get_last_query_token(self, query_feat, query_mask, use_end_query_proj=True):
        """Select the last valid query token for each sample (used for proposal scoring)."""
        if query_mask is None:
            return query_feat[:, -1, :]

        lengths = query_mask.sum(dim=1).long()
        lengths = torch.clamp(lengths, min=1)
        last_indices = lengths - 1
        batch_indices = torch.arange(query_feat.size(0), device=query_feat.device)
        end_qurey_feat = query_feat[batch_indices, last_indices, :]
        
        if use_end_query_proj:
            end_qurey_feat = self.end_query_input_proj(end_qurey_feat)
        return end_qurey_feat

    def encode_query(self, query_feat, query_mask):
        encoded_query = self.encode_input(query_feat, query_mask, self.query_input_proj, self.query_encoder, None)  # (N, Lq, D)
        video_query = self.get_modularized_queries(encoded_query, query_mask)  # (N, D)
        return video_query

    def compute_score_weights(self, query_feat, query_mask=None):
        """Return the fixed scalar fusion weight from cfg."""
        bsz = query_feat.size(0) if query_feat.dim() >= 2 else 1
        w = float(getattr(self.config, 'fixed_score_weight', 0.6))
        vid_weight = torch.full((bsz, 1), w, device=query_feat.device)
        return vid_weight, None

    def encode_context(self, clip_video_feat, frame_video_feat, video_mask=None):
        if frame_video_feat.shape[1] != 128:
            fix = 128 - frame_video_feat.shape[1]
            temp_feat = 0.0 * frame_video_feat.mean(dim=1, keepdim=True).repeat(1, fix, 1)
            frame_video_feat = torch.cat([frame_video_feat, temp_feat], dim=1)

            temp_mask = 0.0 * video_mask.mean(dim=1, keepdim=True).repeat(1, fix).type_as(video_mask)
            video_mask = torch.cat([video_mask, temp_mask], dim=1)

        # === Standard encoding (no domain token in sequence) ===
        clip_aligned_feats = self.encode_input(frame_video_feat, video_mask,
                                               self.clip_aligned_input_proj, self.clip_aligned_encoder,
                                               None, self.clip_aligned_weight_token)
        task_specific_feats = self.encode_input(frame_video_feat, video_mask,
                                                self.task_specific_input_proj, self.task_specific_encoder,
                                                None, self.task_specific_weight_token)

        # Apply video_mask (zero out padding)
        mask3d = video_mask.unsqueeze(-1).expand_as(clip_aligned_feats)
        clip_aligned_feats = torch.where(mask3d == 1.0, clip_aligned_feats, clip_aligned_feats * 0.)
        task_specific_feats = torch.where(mask3d == 1.0, task_specific_feats, task_specific_feats * 0.)

        return task_specific_feats, clip_aligned_feats, frame_video_feat

    @staticmethod
    def encode_input(feat, mask, input_proj_layer, encoder_layer, pos_embed_layer,
                     weight_token=None):
        """
        Args:
            feat: (N, L, D_input), torch.float32
            mask: (N, L) or (N, Lq, L), torch.float32, 1 indicates valid
            input_proj_layer: down project input
            encoder_layer: encoder layer
            pos_embed_layer: positional embedding layer
        """
        feat = input_proj_layer(feat)
        if pos_embed_layer is not None:
            feat = pos_embed_layer(feat)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)  # (N, 1, L)
        if weight_token is not None:
            return encoder_layer(feat, mask, weight_token)
        else:
            return encoder_layer(feat, mask)

    def get_modularized_queries(self, encoded_query, query_mask):
        """
        Args:
            encoded_query: (N, L, D)
            query_mask: (N, L)
        """
        modular_attention_scores = self.modular_vector_mapping(encoded_query)  # (N, L, 1)
        modular_attention_scores = F.softmax(mask_logits(modular_attention_scores, query_mask.unsqueeze(2)), dim=1)
        modular_queries = torch.einsum("blm,bld->bmd", modular_attention_scores, encoded_query)  # (N, 1, D)
        return modular_queries.squeeze(1)  # squeeze(1) only; .squeeze() would drop the batch dim when batch_size=1

    @staticmethod
    def get_clip_aligned_scores(modularied_query, context_feat, mask=None,
                                return_indices=False):
        modularied_query = F.normalize(modularied_query, dim=-1)
        context_feat = F.normalize(context_feat, dim=-1)

        clip_level_query_context_scores = torch.matmul(context_feat, modularied_query.t()).permute(2, 1, 0)  # (Nq, Lc, Nv)

        if mask is not None:
            mask = mask.transpose(0, 1).unsqueeze(0)  # (1, Lc, Nv)

            if mask.shape[1] != clip_level_query_context_scores.shape[1]:
                fix = clip_level_query_context_scores.shape[1] - mask.shape[1]
                temp_mask = 0.0 * mask.mean(dim=1, keepdim=True).repeat(1, fix, 1)
                mask = torch.cat([mask, temp_mask], dim=1)

            clip_level_query_context_scores = mask_logits(clip_level_query_context_scores, mask)

        query_context_scores, indices = torch.max(clip_level_query_context_scores, dim=1)  # (Nq, Nv)

        if return_indices:
            return query_context_scores, indices
        return query_context_scores

    @staticmethod
    def get_unnormalized_clip_aligned_scores(modularied_query, context_feat, mask=None):
        query_context_scores = torch.matmul(context_feat, modularied_query.t()).permute(2, 1, 0)
        output_query_context_scores, _ = torch.max(query_context_scores, dim=1)
        return output_query_context_scores

    def get_pred_from_raw_query(self, query_feat, query_mask, query_labels=None,
                                video_proposal_feat=None, task_specific_feats=None, vid_mask=None,
                                return_query_feats=False, return_indices=False,
                                video_query=None, query_anchor=None):

        if video_query is None:
            video_query = self.encode_query(query_feat, query_mask)
        if query_anchor is None:
            query_anchor = self.get_last_query_token(query_feat, query_mask)

        vid_score_weights, _ = self.compute_score_weights(query_feat, query_mask)

        if return_indices:
            clip_aligned_scores, clip_aligned_max_indices = self.get_clip_aligned_scores(
                query_anchor, video_proposal_feat, vid_mask, return_indices=True)
            task_specific_scores, task_specific_max_indices = self.get_clip_aligned_scores(
                video_query, task_specific_feats, vid_mask, return_indices=True)
            return clip_aligned_scores, task_specific_scores, clip_aligned_max_indices, task_specific_max_indices, vid_score_weights

        clip_aligned_scores = self.get_clip_aligned_scores(
            query_anchor, video_proposal_feat, vid_mask)
        task_specific_scores = self.get_clip_aligned_scores(
            video_query, task_specific_feats, vid_mask)

        if return_query_feats:
            clip_aligned_scores_ = self.get_unnormalized_clip_aligned_scores(
                query_anchor, video_proposal_feat, vid_mask)
            task_specific_scores_ = self.get_unnormalized_clip_aligned_scores(
                video_query, task_specific_feats, vid_mask)
            return clip_aligned_scores, clip_aligned_scores_, task_specific_scores, task_specific_scores_, vid_score_weights

        return clip_aligned_scores, task_specific_scores, vid_score_weights


def mask_logits(target, mask):
    return target * mask + (1 - mask) * (-1e10)
