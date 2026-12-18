import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerScale(nn.Module):
    """
    LayerScale gate: per-channel(or per-feature) learnable scale.
    - For Linear: shape = (D,)
    - For Conv2d: shape = (C, 1, 1)
    init_value=0.0 -> near pass-through at init (y approximately equals x)
    """
    def __init__(self, dim: int, kind: str = "linear", init_value: float = 0.0):
        super().__init__()
        if kind == "linear":
            self.gamma = nn.Parameter(torch.ones(dim) * init_value)  # (D,)
        elif kind == "conv2d":
            self.gamma = nn.Parameter(torch.ones(dim, 1, 1) * init_value)  # (C,1,1)
        else:
            raise ValueError(f"Unsupported kind: {kind}")
        
        self.gamma._no_reinit = True
        self.kind = kind

    def forward(self, x):
        # x shape:
        #  - linear: (B, *, D)
        #  - conv2d: (B, C, H, W)
        return x * self.gamma


class GatedResidual(nn.Module):
    """
    y = x + LayerScale(gate) * f(x)
    """
    def __init__(
        self,
        f: nn.Module,
        dim: int,
        kind: str = "linear",
        init_value: float = 0.0,  # 0.0 -> pass-through at initialization
        layer_norm: bool = False,
    ):
        super().__init__()
        self.f = f
        self.kind = kind
        self.gate = LayerScale(dim=dim, kind=kind, init_value=init_value)
        self.layer_norm = nn.LayerNorm(dim) if layer_norm else nn.Identity()

    def forward(self, add_tensor, input_tensor):
        fx = self.f(add_tensor)
        gated = self.gate(fx)
        output = self.layer_norm(input_tensor + gated)
        return output
    
    
class RotaryEmbedding(nn.Module):
    """Rotary position embedding helper that generates cos/sin for QK-only application."""
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, seq_len, device, dtype=torch.float32):
        t = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        return cos, sin


def rotate_half(x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)


def onehot(indexes, N=None):
    """
    Creates a one-representation of indexes with N possible entries
    if N is not specified, it will suit the maximum index appearing.
    indexes is a long-tensor of indexes
    """
    if N is None: 
        N = indexes.max() + 1
    sz = list(indexes.size())
    output = indexes.new().long().resize_(*sz, N).zero_()
    output.scatter_(-1, indexes.unsqueeze(-1), 1)
    return output

class clip_nce(nn.Module):
    def __init__(self, reduction='mean'):
        super(clip_nce, self).__init__()
        self.reduction = reduction

    def forward(self, labels, label_dict, q2ctx_scores=None, contexts=None, queries=None,
                sample_weights=None, return_per_sample=False):

        if q2ctx_scores is None:
            raise ValueError("q2ctx_scores is required for clip_nce.")

        device = q2ctx_scores.device
        query_bsz = q2ctx_scores.shape[0]
        vid_bsz = q2ctx_scores.shape[1]
        if isinstance(labels, torch.Tensor):
            label_tensor = labels.long().to(device)
        else:
            label_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)

        diagonal = torch.arange(query_bsz, device=device)
        t2v_nominator = q2ctx_scores[diagonal, label_tensor]

        t2v_nominator = torch.logsumexp(t2v_nominator.unsqueeze(1), dim=1)

        t2v_denominator = torch.logsumexp(q2ctx_scores, dim=1)
        t2v_term = t2v_denominator - t2v_nominator

        v2t_nominator = q2ctx_scores.new_zeros(vid_bsz)
        v2t_denominator = q2ctx_scores.new_zeros(vid_bsz)

        for i, label in label_dict.items():
            v2t_nominator[i] = torch.logsumexp(q2ctx_scores[label, i], dim=0)
            v2t_denominator[i] = torch.logsumexp(q2ctx_scores[:, i], dim=0)

        v2t_term = v2t_denominator - v2t_nominator

        per_query_loss = t2v_term
        if return_per_sample:
            return per_query_loss

        def weighted_mean(values, weights):
            if weights is None:
                return values.mean()
            weight_sum = weights.sum().clamp(min=1e-6)
            return (values * weights).sum() / weight_sum

        weights = None
        if sample_weights is not None:
            weights = sample_weights.reshape(-1).to(device, dtype=q2ctx_scores.dtype)

        t2v_loss = weighted_mean(t2v_term, weights)

        if weights is None:
            v2t_loss = v2t_term.mean()
        else:
            video_weights = torch.zeros_like(v2t_term)
            counts = torch.zeros_like(v2t_term)
            video_weights.scatter_add_(0, label_tensor, weights)
            counts.scatter_add_(0, label_tensor, torch.ones_like(weights, dtype=q2ctx_scores.dtype))
            default_weight = weights.mean()
            mask = counts > 0
            avg_weights = torch.empty_like(video_weights)
            avg_weights[mask] = video_weights[mask] / counts[mask]
            avg_weights[~mask] = default_weight
            v2t_loss = weighted_mean(v2t_term, avg_weights)

        total_loss = t2v_loss + v2t_loss

        return total_loss


class TrainablePositionalEncoding(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings."""
    def __init__(self, max_position_embeddings, hidden_size, dropout=0.1):
        super(TrainablePositionalEncoding, self).__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_feat):
        bsz, seq_length = input_feat.shape[:2]
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_feat.device)
        position_ids = position_ids.unsqueeze(0).repeat(bsz, 1)  # (N, L)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = self.LayerNorm(input_feat + position_embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def add_position_emb(self, input_feat):
        bsz, seq_length = input_feat.shape[:2]
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_feat.device)
        position_ids = position_ids.unsqueeze(0).repeat(bsz, 1)  # (N, L)
        position_embeddings = self.position_embeddings(position_ids)
        return input_feat + position_embeddings


class LinearLayer(nn.Module):
    """linear layer configurable with layer normalization, dropout, ReLU."""
    def __init__(self, in_hsz, out_hsz, layer_norm=True, dropout=0.1, relu=True, use_gated_residual=True):
        super(LinearLayer, self).__init__()
        self.relu = relu
        self.layer_norm = layer_norm
        self.use_gated_residual = use_gated_residual
        if layer_norm:
            self.LayerNorm = nn.LayerNorm(in_hsz)
        layers = [nn.Dropout(dropout), nn.Linear(in_hsz, out_hsz), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)
        if use_gated_residual:
            self.gated_net = GatedResidual(self.net, dim=out_hsz, kind="linear", init_value=0.0)
        self.out_layer_norm = nn.LayerNorm(out_hsz)

    def forward(self, x):
        """(N, L, D)"""
        if self.layer_norm:
            x = self.LayerNorm(x)
        if self.use_gated_residual:
            x = self.gated_net(x, x)
        else:
            x = self.out_layer_norm(self.net(x))
        return x  # (N, L, D)


class DyGMMBlock(nn.Module):
    def __init__(self, config):
        super(DyGMMBlock, self).__init__()
        self.attn0 = BertAttention(config)
        self.attn1 = BertAttention(config, wid=0.5)
        self.attn2 = BertAttention(config, wid=1.0)
        self.attn3 = BertAttention(config, wid=5.0)
        self.attn4 = BertAttention(config, wid=10.0)
        self.attn5 = BertAttention(config, wid=3.0)
        self.attn6 = BertAttention(config, wid=0.1)
        self.attn7 = BertAttention(config, wid=8.0)


        self.ca = BertCrossAttention(config)
        self.layer1 = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.layer2 = nn.Linear(config.hidden_size, config.frame_len)

        self.sft_factor = config.sft_factor
        self.frame_len = config.frame_len

    def forward(self, input_tensor, attention_mask=None, weight_token=None):
        o0 = self.attn0(input_tensor, attention_mask).unsqueeze(-1)
        o1 = self.attn1(input_tensor, attention_mask).unsqueeze(-1)
        o2 = self.attn2(input_tensor, attention_mask).unsqueeze(-1)
        o3 = self.attn3(input_tensor, attention_mask).unsqueeze(-1)
        o4 = self.attn4(input_tensor, attention_mask).unsqueeze(-1)
        o5 = self.attn5(input_tensor, attention_mask).unsqueeze(-1)
        o6 = self.attn6(input_tensor, attention_mask).unsqueeze(-1)
        o7 = self.attn7(input_tensor, attention_mask).unsqueeze(-1)

        oo = torch.cat([o0, o1, o2, o3, o4, o5, o6, o7], dim=-1)

        weight_token = weight_token.to(oo.device).type_as(oo).repeat(oo.shape[0], 1, 1)
        weight = []
        for i in range(oo.shape[-1]):
            temp_token = self.ca(weight_token, oo[..., i], attention_mask)
            weight.append(temp_token)

        weight = torch.cat(weight, dim=1)
        weight = self.layer1(weight)
        weight = self.dropout(F.relu(weight))
        weight = self.layer2(weight)

        weight = F.softmax(weight.permute(0, 2, 1) / self.sft_factor, dim=-1)
        out = torch.sum(oo * weight.unsqueeze(2).repeat(1, 1, oo.shape[2], 1), dim=-1)
        return out


class FeedForward(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layer1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.layer2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.layer1(x)
        x = self.dropout(F.relu(x))
        x = self.layer2(x)
        return x

class BertAttention(nn.Module):
    def __init__(self, config, wid=None):
        super(BertAttention, self).__init__()
        self.use_gated_residual = getattr(config, 'use_gated_residual', True)

        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout1 = nn.Dropout(config.hidden_dropout_prob)
        self.dropout2 = nn.Dropout(config.hidden_dropout_prob)

        self.self = BertSelfAttention(config, wid=wid)
        self.self_out = nn.Sequential(self.dropout1, self.norm1)

        if self.use_gated_residual:
            self.gated_self = GatedResidual(self.self_out, dim=config.hidden_size, kind="linear", init_value=0.0)

        self.output = FeedForward(config.hidden_size, int(4*config.hidden_size), config.hidden_dropout_prob)
        self.output_seq = nn.Sequential(self.dropout2)

        self.init_value = 0.0 if config.is_gated else 1.0

        if self.use_gated_residual:
            self.output_gated = GatedResidual(self.output_seq, dim=config.hidden_size, kind="linear", init_value=0.0, layer_norm=True)

    def forward(self, input_tensor, attention_mask=None):
        """
        Args:
            input_tensor: (N, L, D)
            attention_mask: (N, L)
        """
        self_output = self.self(input_tensor, input_tensor, input_tensor, attention_mask)
        if self.use_gated_residual:
            self_output = self.gated_self(self_output, input_tensor)
        else:
            self_output = self.norm1(self.dropout1(self_output) + input_tensor)

        input_tensor = self_output

        tmp = self.output(input_tensor)
        if self.use_gated_residual:
            input_tensor = self.output_gated(tmp, input_tensor)
        else:
            input_tensor = self.norm2(self.dropout2(tmp) + input_tensor)
        return input_tensor


class BertCrossAttention(nn.Module):
    def __init__(self, config):
        super(BertCrossAttention, self).__init__()
        self.self = BertSelfAttention(config, use_rope=False)
        self.output = FeedForward(config.hidden_size, int(1*config.hidden_size), config.hidden_dropout_prob)

        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout1 = nn.Dropout(config.hidden_dropout_prob)
        self.dropout2 = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, query, input_tensor, attention_mask=None):
        """
        Args:
            input_tensor: (N, L, D)
            attention_mask: (N, L)
        """
        self_output = self.self(query, input_tensor, input_tensor, attention_mask)

        self_output = self.dropout1(self_output)
        query = self.norm1(query + self_output)
        tmp = self.output(query)
        tmp = self.dropout2(tmp)
        query = self.norm2(query + tmp)
        return query


class BertSelfAttention(nn.Module):
    def __init__(self, config, wid=None, use_rope=True):
        super(BertSelfAttention, self).__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("The hidden size (%d) is not a multiple of the number of attention heads (%d)" % (
                config.hidden_size, config.num_attention_heads))
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.wid = wid
        self.use_rope = use_rope
        self.frame_len = getattr(config, 'frame_len', None)
        if self.use_rope:
            self.rotary_emb = RotaryEmbedding(self.attention_head_size, base=10000)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)  # (N, L, nh, dh)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)  # (N, nh, L, dh)

    def generate_gauss_weight(self, props_len, width, device=None):
        if device is None:
            device = torch.device('cpu')
        center = torch.arange(props_len).to(device) / props_len
        width = width * torch.ones(props_len).to(device)
        weight = torch.linspace(0, 1, props_len)
        weight = weight.view(1, -1).expand(center.size(0), -1).to(device)
        center = center.unsqueeze(-1)
        width = width.unsqueeze(-1).clamp(1e-2) / 9

        w = 0.3989422804014327

        weight = w/width*torch.exp(-(weight-center)**2/(2*width**2))

        return weight/weight.max(dim=-1, keepdim=True)[0]

    def forward(self, query_states, key_states, value_states, attention_mask=None):
        """
        Args:
            query_states: (N, Lq, D)
            key_states: (N, L, D)
            value_states: (N, L, D)
            attention_mask: (N, Lq, L)
        """

        mixed_query_layer = self.query(query_states)
        mixed_key_layer = self.key(key_states)
        mixed_value_layer = self.value(value_states)
        # transpose
        query_layer = self.transpose_for_scores(mixed_query_layer)  # (N, nh, Lq, dh)
        key_layer = self.transpose_for_scores(mixed_key_layer)  # (N, nh, L, dh)
        value_layer = self.transpose_for_scores(mixed_value_layer)  # (N, nh, L, dh)
        # Take the dot product between "query" and "key" to get the raw attention scores.
        
        if self.use_rope:
            q_len = query_layer.size(-2)
            k_len = key_layer.size(-2)

            max_len = max(q_len, k_len)
            cos, sin = self.rotary_emb(max_len, query_layer.device, dtype=query_states.dtype)
            query_layer = apply_rotary_pos_emb(query_layer, cos[:, :, :q_len, :], sin[:, :, :q_len, :])
            key_layer = apply_rotary_pos_emb(key_layer, cos[:, :, :k_len, :], sin[:, :, :k_len, :])
         
        attention_scores_ori = torch.matmul(query_layer, key_layer.transpose(-1, -2))  # (N, nh, Lq, L)

        attention_scores_ori = attention_scores_ori / math.sqrt(self.attention_head_size)

        attention_scores = attention_scores_ori
        if self.wid is not None:
            gmm_mask = self.generate_gauss_weight(attention_scores.shape[-1], self.wid,
                                                  device=query_states.device)
            gmm_mask = gmm_mask.unsqueeze(0).unsqueeze(0)
            attention_scores = attention_scores_ori * gmm_mask
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        if attention_mask is not None:
            attention_mask = (1 - attention_mask.unsqueeze(1)) * -10000.  # (N, 1, Lq, L)
            attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs = self.dropout(attention_probs)
        # compute output context

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        return context_layer
