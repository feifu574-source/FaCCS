import os
import sys
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.normpath(os.path.join(THIS_DIR, '..', '..'))
MODELS_DIR = os.path.normpath(os.path.join(THIS_DIR, '..', 'models'))

try:
    from MMinterest.models.fatigue_state import FatigueStateModule
    from MMinterest.models.stop_mechanism import StopMechanismModel, decode_stop_probability
except ImportError:
    if PROJECT_ROOT not in sys.path:
        sys.path.append(PROJECT_ROOT)
    try:
        from MMinterest.models.fatigue_state import FatigueStateModule
        from MMinterest.models.stop_mechanism import StopMechanismModel, decode_stop_probability
    except ImportError:
        if MODELS_DIR not in sys.path:
            sys.path.append(MODELS_DIR)
        from fatigue_state import FatigueStateModule
        from stop_mechanism import StopMechanismModel, decode_stop_probability


# =========================================================
# Basic utility
# =========================================================
def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int):
    mask = mask.float()
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    x = x * mask
    denom = mask.sum(dim=dim).clamp(min=1e-6)
    return x.sum(dim=dim) / denom


def l1_normalize_features(x: torch.Tensor) -> torch.Tensor:
    denom = x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return x / denom


class MaskedAttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        score = self.score(x).squeeze(-1)
        score = score.masked_fill(~mask.bool(), -1e9)
        weight = torch.softmax(score, dim=-1).unsqueeze(-1)
        pooled = (x * weight).sum(dim=1)
        pooled = pooled * mask.any(dim=1, keepdim=True).to(pooled.dtype)
        return pooled


# =========================================================
# Module 1-1: content representation calibrator
# ---------------------------------------------------------
# Purpose:
# 1) map raw frozen segment features into recommendation space
# 2) fuse trainable cluster embedding
# 3) DO NOT inject progress / duration / exploration here
# =========================================================
class ContentRepresentationCalibrator(nn.Module):
    def __init__(self, d_in=1024, d_model=256, n_clusters=500, dropout=0.1):
        super().__init__()
        self.mapping = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.cluster_emb = nn.Embedding(n_clusters + 1, d_model, padding_idx=0)
        self.fuse_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _check_cluster_range(self, cluster_ids: torch.Tensor) -> None:
        max_id = self.cluster_emb.num_embeddings - 1
        min_val = int(cluster_ids.min().item())
        max_val = int(cluster_ids.max().item())
        if min_val < 0 or max_val > max_id:
            raise ValueError(
                f'cluster_id out of range: valid=[0, {max_id}], got min={min_val}, max={max_val}'
            )

    def forward(self, feats: torch.Tensor, cluster_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        feats:       [B, L, d_in]
        cluster_ids: [B, L]
        mask:        [B, L]
        return:      [B, L, d_model]
        """
        mapped = self.mapping(feats)
        self._check_cluster_range(cluster_ids)
        cluster = self.cluster_emb(cluster_ids)
        beta = torch.sigmoid(self.fuse_gate(torch.cat([mapped, cluster], dim=-1)))
        content = beta * mapped + (1.0 - beta) * cluster
        content = self.dropout(self.ln(content))
        content = content * mask.unsqueeze(-1).to(content.dtype)
        return content


# =========================================================
# Module 1-2: build history video-level content from flattened
# history segment content.
# ---------------------------------------------------------
# IMPORTANT:
# history_segment_counts = how many valid history segments belong
# to each history video. It is NOT raw playing time in ms.
# =========================================================
class HistoryContentBuilder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        hist_seg_content: torch.Tensor,
        hist_seg_mask: torch.Tensor,
        history_segment_counts: torch.Tensor,
        history_item_mask: torch.Tensor,
    ):
        """
        hist_seg_content:       [B, L_hist, D]
        hist_seg_mask:          [B, L_hist]
        history_segment_counts: [B, K]
        history_item_mask:      [B, K]

        returns:
          hist_item_content: [B, K, D]
          hist_item_mask:    [B, K]
        """
        B, L_hist, D = hist_seg_content.shape
        K = history_segment_counts.size(1)
        device = hist_seg_content.device

        hist_item_content = torch.zeros(B, K, D, device=device, dtype=hist_seg_content.dtype)
        hist_item_mask = history_item_mask.bool().clone()

        for b in range(B):
            ptr = 0
            for k in range(K):
                if not bool(history_item_mask[b, k]):
                    hist_item_mask[b, k] = False
                    continue

                seg_n = int(history_segment_counts[b, k].item())
                if seg_n <= 0:
                    hist_item_mask[b, k] = False
                    continue
                end = min(ptr + seg_n, L_hist)
                seg_x = hist_seg_content[b, ptr:end]
                seg_m = hist_seg_mask[b, ptr:end]

                if seg_x.numel() == 0 or seg_m.sum() <= 0:
                    hist_item_mask[b, k] = False
                    ptr = end
                    continue

                hist_item_content[b, k] = masked_mean(seg_x, seg_m, dim=0)
                ptr = end

        return hist_item_content, hist_item_mask


# =========================================================
# Module 2: history content encoder
# ---------------------------------------------------------
# Encode history video-level content into:
# - hist_encoded: sequence representation
# - u_cont: user current content state
# =========================================================
class HistoryContentEncoder(nn.Module):
    def __init__(self, d_model=256, num_layers=1, dropout=0.1, bidirectional=False, num_heads=4):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = MaskedAttentionPool(d_model)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, hist_item_content: torch.Tensor, hist_item_mask: torch.Tensor):
        B, K, D = hist_item_content.shape
        device = hist_item_content.device
        dtype = hist_item_content.dtype
        hist_encoded = torch.zeros(B, K, D, device=device, dtype=dtype)
        u_cont = torch.zeros(B, D, device=device, dtype=dtype)

        valid_rows = hist_item_mask.any(dim=1)
        if valid_rows.any():
            valid_content = hist_item_content[valid_rows]
            valid_mask = hist_item_mask[valid_rows]
            valid_hist_encoded = self.encoder(
                valid_content,
                src_key_padding_mask=~valid_mask.bool(),
            )
            valid_hist_encoded = self.out_norm(valid_hist_encoded)
            valid_u_cont = self.pool(valid_hist_encoded, valid_mask)
            hist_encoded[valid_rows] = valid_hist_encoded
            u_cont[valid_rows] = valid_u_cont

        hist_encoded = hist_encoded * hist_item_mask.unsqueeze(-1).to(hist_encoded.dtype)
        return hist_encoded, u_cont


# =========================================================
# Module 3: user-segment interaction encoder
# ---------------------------------------------------------
# Use history content state and current segment content to produce
# segment-wise interaction state h_t for mismatch head.
# =========================================================
class UserSegmentInteractionEncoder(nn.Module):
    def __init__(self, d_model=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model * 5 + 1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        u_cont: torch.Tensor,
        hist_encoded: torch.Tensor,
        hist_item_mask: torch.Tensor,
        cur_content: torch.Tensor,
        seg_mask: torch.Tensor,
    ):
        B, T, D = cur_content.shape
        h_seg = cur_content.clone()
        mismatch_cues = cur_content.new_zeros(B, T, 6)
        valid_rows = hist_item_mask.any(dim=1)

        prev_cur = torch.cat([cur_content[:, :1], cur_content[:, :-1]], dim=1)
        jump_norm = torch.sqrt(((cur_content - prev_cur) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        jump_norm = torch.cat([torch.zeros_like(jump_norm[:, :1]), jump_norm[:, 1:]], dim=1)
        mismatch_cues[:, :, 2:3] = jump_norm

        if valid_rows.any():
            q = self.query_proj(cur_content[valid_rows])
            key_padding_mask = ~hist_item_mask[valid_rows].bool()
            attn_out, _ = self.cross_attn(
                query=q,
                key=hist_encoded[valid_rows],
                value=hist_encoded[valid_rows],
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            u_rep = u_cont[valid_rows].unsqueeze(1).expand(-1, T, -1)
            cur_valid = cur_content[valid_rows]
            delta = cur_valid - attn_out
            abs_delta = delta.abs()
            prod = cur_valid * attn_out
            sim = F.cosine_similarity(cur_valid, attn_out, dim=-1, eps=1e-6).unsqueeze(-1)
            gap_norm = torch.sqrt((delta ** 2).mean(dim=-1, keepdim=True) + 1e-6)
            user_gap = torch.sqrt(((cur_valid - u_rep) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
            seg_valid = seg_mask[valid_rows].unsqueeze(-1).float()
            gap_sum = (gap_norm * seg_valid).cumsum(dim=1)
            gap_cnt = seg_valid.cumsum(dim=1)
            user_gap_sum = (user_gap * seg_valid).cumsum(dim=1)
            user_gap_cnt = seg_valid.cumsum(dim=1)
            prev_gap_sum = torch.cat([torch.zeros_like(gap_sum[:, :1]), gap_sum[:, :-1]], dim=1)
            prev_gap_cnt = torch.cat([torch.zeros_like(gap_cnt[:, :1]), gap_cnt[:, :-1]], dim=1)
            prev_user_sum = torch.cat([torch.zeros_like(user_gap_sum[:, :1]), user_gap_sum[:, :-1]], dim=1)
            prev_user_cnt = torch.cat([torch.zeros_like(user_gap_cnt[:, :1]), user_gap_cnt[:, :-1]], dim=1)
            gap_prefix_mean = prev_gap_sum / prev_gap_cnt.clamp(min=1.0)
            user_prefix_mean = prev_user_sum / prev_user_cnt.clamp(min=1.0)
            gap_surprise = (gap_norm - gap_prefix_mean) * seg_valid
            user_gap_surprise = (user_gap - user_prefix_mean) * seg_valid
            mismatch_feat = torch.cat([cur_valid, attn_out, abs_delta, prod, u_rep, sim], dim=-1)
            delta_feat = torch.cat([delta, abs_delta, sim], dim=-1)
            h_valid = self.ffn(mismatch_feat)
            delta_res = self.delta_proj(delta_feat)
            h_valid = self.ln(cur_content[valid_rows] + self.dropout(h_valid + delta_res))
            h_seg[valid_rows] = h_valid
            mismatch_cues[valid_rows, :, 0:1] = gap_norm
            mismatch_cues[valid_rows, :, 1:2] = 1.0 - sim
            mismatch_cues[valid_rows, :, 3:4] = user_gap
            mismatch_cues[valid_rows, :, 4:5] = gap_surprise
            mismatch_cues[valid_rows, :, 5:6] = user_gap_surprise

        h_seg = h_seg * seg_mask.unsqueeze(-1).to(h_seg.dtype)
        mismatch_cues = mismatch_cues * seg_mask.unsqueeze(-1).to(mismatch_cues.dtype)
        return {
            "h_seg": h_seg,
            "mismatch_cues": mismatch_cues,
        }


# =========================================================
# Full main model
# ---------------------------------------------------------
# Final agreed logic:
# 1) content calibration for both current and history side
# 2) history content encoding
# 3) user-segment interaction -> h_seg
# 4) fatigue_state module -> z_fat
# 5) stop_mechanism module -> mismatch/fatigue/gate/bias/hazard
# 6) decode stop probability from hazard
# =========================================================
class ShortVideoStopMainModel(nn.Module):
    def __init__(
        self,
        seg_in_dim=1024,
        hist_in_dim=1024,
        d_model=256,
        n_clusters=500,
        history_len=50,
        num_interests=4,
        session_dim=6,
        d_fat=64,
        num_buckets=8,
        num_heads=4,
        dropout=0.1,
        type_num_classes=3,
    ):
        super().__init__()
        # content branch
        self.cur_calibrator = ContentRepresentationCalibrator(seg_in_dim, d_model, n_clusters, dropout)
        self.hist_calibrator = ContentRepresentationCalibrator(hist_in_dim, d_model, n_clusters, dropout)
        self.history_builder = HistoryContentBuilder()
        self.history_encoder = HistoryContentEncoder(d_model=d_model, num_layers=1, dropout=dropout, bidirectional=False)
        self.interaction_encoder = UserSegmentInteractionEncoder(d_model=d_model, num_heads=num_heads, dropout=dropout)

        # fatigue-state branch
        self.fatigue_state = FatigueStateModule(
            d_model=d_model,
            history_len=history_len,
            num_interests=num_interests,
            session_dim=session_dim,
            z_dim=d_fat,
            pooling="mean",
            sim_readout_mode="vector",
            dropout=dropout,
        )

        # stop mechanism branch
        self.stop_mechanism = StopMechanismModel(
            d_model=d_model,
            d_fat=d_fat,
            num_buckets=num_buckets,
            head_hidden_dim=128,
            dropout=dropout,
        )

        # behavior type auxiliary head
        self.type_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, type_num_classes),
        )

        # fatigue probe head：监督 z_fat 编码会话状态
        # 预测目标：[log(depth+1)/log(51), clamp(recent_sim_count/5, 0, 1)]
        self.fatigue_probe = nn.Linear(d_fat, 2)

    def forward(
        self,
        X_cur: torch.Tensor,
        C_cur: torch.Tensor,
        m_seg: torch.Tensor,
        X_hist_seg: torch.Tensor,
        C_hist_seg: torch.Tensor,
        m_hist_seg: torch.Tensor,
        history_segment_counts: torch.Tensor,
        history_item_mask: torch.Tensor,
        session_stats: torch.Tensor,
        duration: torch.Tensor,
    ):
        """
        Inputs
        ------
        X_cur:                [B, T, seg_in_dim]
        C_cur:                [B, T]
        m_seg:                [B, T]
        X_hist_seg:           [B, L_hist, hist_in_dim]
        C_hist_seg:           [B, L_hist]
        m_hist_seg:           [B, L_hist]
        history_segment_counts:[B, K]
        history_item_mask:    [B, K]
        session_stats:        [B, d_s]
        duration:             [B] or [B, 1]
        """
        # 0) SegMM original pipeline normalizes visual features before encoding.
        X_cur = l1_normalize_features(X_cur)
        X_hist_seg = l1_normalize_features(X_hist_seg)

        # 1) content calibration
        cur_content = self.cur_calibrator(X_cur, C_cur, m_seg)                      # [B, T, d]
        hist_content_flat = self.hist_calibrator(X_hist_seg, C_hist_seg, m_hist_seg) # [B, L_hist, d]

        # 2) build history video-level content + history encoding
        hist_item_content, hist_item_mask = self.history_builder(
            hist_seg_content=hist_content_flat,
            hist_seg_mask=m_hist_seg,
            history_segment_counts=history_segment_counts,
            history_item_mask=history_item_mask,
        )
        hist_encoded, u_cont = self.history_encoder(hist_item_content, hist_item_mask)
        no_history_row = ~hist_item_mask.any(dim=1)

        # 3) user-segment interaction -> h_seg
        inter_out = self.interaction_encoder(
            u_cont=u_cont,
            hist_encoded=hist_encoded,
            hist_item_mask=hist_item_mask,
            cur_content=cur_content,
            seg_mask=m_seg,
        )
        h_seg = inter_out["h_seg"]
        mismatch_cues = inter_out["mismatch_cues"]

        # 4) fatigue state -> z_fat
        # R is computed inside fatigue_state from calibrated content
        fat_out = self.fatigue_state(
            cur_content=cur_content,
            cur_seg_mask=m_seg,
            hist_item_content=hist_item_content,
            hist_item_mask=hist_item_mask,
            session_stats=session_stats,
        )
        z_fat = fat_out["z_fat"]
        probe_pred = self.fatigue_probe(z_fat)  # [B, 2]

        # 5) stop mechanism + bias modulation -> lambda_t
        stop_out = self.stop_mechanism(
            h_seg=h_seg,
            mismatch_cues=mismatch_cues,
            z_fat=z_fat,
            seg_mask=m_seg,
            duration=duration,
            bucket_ids=None,
        )

        lambda_t = stop_out["lambda_t"]
        p_stop = decode_stop_probability(lambda_t, m_seg)

        # 6) auxiliary behavior type logits
        h_global = masked_mean(h_seg, m_seg, dim=1)
        type_logits = self.type_head(h_global)

        return {
            # content branch
            "cur_content":       cur_content,
            "hist_content_flat": hist_content_flat,
            "hist_item_content": hist_item_content,
            "hist_item_mask":    hist_item_mask,
            "hist_encoded":      hist_encoded,
            "u_cont":            u_cont,
            "h_seg":             h_seg,
            "mismatch_cues":     mismatch_cues,
            "no_history_row":    no_history_row,

            # fatigue branch
            "target_v":   fat_out["target_v"],
            "hist_v":     fat_out["hist_v"],
            "hist_v_mask":fat_out["hist_v_mask"],
            "F_mat":      fat_out["F_mat"],
            "r_feat":     fat_out["r_feat"],
            "s_feat":     fat_out["s_feat"],
            "z_fat":      z_fat,
            "probe_pred": probe_pred,

            # stop mechanism branch
            "m_t":          stop_out["m_t"],
            "m_sem_t":      stop_out["m_sem_t"],
            "m_sur_t":      stop_out["m_sur_t"],
            "m_content_t":  stop_out["m_content_t"],
            "f":            stop_out["f"],
            "s_t":          stop_out["s_t"],
            "bucket_ids":   stop_out["bucket_ids"],
            "p_t":          stop_out["p_t"],
            "d_t":          stop_out["d_t"],
            "e_t":          stop_out["e_t"],
            "lambda_logit": stop_out["lambda_logit"],
            "lambda_t":     lambda_t,
            "p_stop":       p_stop,

            # auxiliary
            "type_logits":  type_logits,
        }


# =========================================================
# Loss
# ---------------------------------------------------------
# Main loss: survival NLL / censor NLL
# Aux loss 1: behavior type classification
# Aux loss 2: pairwise ranking on fused stop drive s_t
# =========================================================
class StopLoss(nn.Module):
    def __init__(
        self,
        alpha_type: float = 0.2,
        beta_pair: float = 0.1,
        pair_margin: float = 0.1,
        gamma_mismatch: float = 0.05,
        gamma_fatigue: float = 0.0,
        gamma_exact_stop: float = 0.20,
        probe_weight: float = 0.05,
    ):
        super().__init__()
        self.alpha_type = alpha_type
        self.beta_pair = beta_pair
        self.pair_margin = pair_margin
        self.gamma_mismatch = gamma_mismatch
        self.gamma_fatigue = gamma_fatigue
        self.gamma_exact_stop = gamma_exact_stop
        self.probe_weight = probe_weight

    @staticmethod
    def _batch_zscore(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean()
        std = x.std(unbiased=False).clamp(min=1e-6)
        return (x - mean) / std

    def survival_loss(self, lambda_t: torch.Tensor, y_stop: torch.Tensor, is_censor: torch.Tensor, seg_mask: torch.Tensor):
        if lambda_t.dim() == 3:
            lambda_t = lambda_t.squeeze(-1)
        seg_mask = seg_mask.float()
        lambda_t = lambda_t * seg_mask

        B, T = lambda_t.shape
        eps = 1e-8
        losses = []
        for b in range(B):
            valid_len = int(seg_mask[b].sum().item())
            if valid_len <= 0:
                continue
            y = int(y_stop[b].item())
            y = max(0, min(y, valid_len - 1))
            prefix = torch.prod(1.0 - lambda_t[b, :y] + eps) if y > 0 else torch.tensor(1.0, device=lambda_t.device)
            if int(is_censor[b].item()) == 1:
                # censored: survive through y
                prob = prefix * (1.0 - lambda_t[b, y] + eps)
            else:
                # true stop at y
                prob = prefix * (lambda_t[b, y] + eps)
            losses.append(-torch.log(prob + eps))
        if len(losses) == 0:
            return lambda_t.new_tensor(0.0)
        return torch.stack(losses).mean()

    def type_loss(self, type_logits: torch.Tensor, behavior_type: torch.Tensor):
        return F.cross_entropy(type_logits, behavior_type)

    def pair_loss(self, s_t: torch.Tensor, y_stop: torch.Tensor, is_censor: torch.Tensor, seg_mask: torch.Tensor):
        if s_t.dim() == 3:
            s_t = s_t.squeeze(-1)
        B, T = s_t.shape
        losses = []
        for b in range(B):
            if int(is_censor[b].item()) == 1:
                continue
            valid_len = int(seg_mask[b].sum().item())
            if valid_len <= 0:
                continue
            y = int(y_stop[b].item())
            y = max(0, min(y, valid_len - 1))
            valid_prefix = int(seg_mask[b, :y].sum().item())
            if valid_prefix <= 0:
                continue
            pos = s_t[b, y]
            neg = s_t[b, :y][seg_mask[b, :y].bool()]
            if neg.numel() == 0:
                continue
            loss_b = F.relu(self.pair_margin - (pos - neg)).mean()
            losses.append(loss_b)
        if len(losses) == 0:
            return s_t.new_tensor(0.0)
        return torch.stack(losses).mean()

    def mismatch_peak_loss(self, m_t: torch.Tensor, y_stop: torch.Tensor, is_censor: torch.Tensor, seg_mask: torch.Tensor):
        if m_t.dim() == 3:
            m_t = m_t.squeeze(-1)
        losses = []
        for b in range(m_t.size(0)):
            if int(is_censor[b].item()) == 1:
                continue
            valid_len = int(seg_mask[b].sum().item())
            if valid_len <= 1:
                continue
            y = int(y_stop[b].item())
            y = max(0, min(y, valid_len - 1))
            prefix = m_t[b, :y][seg_mask[b, :y].bool()]
            suffix = m_t[b, y + 1:valid_len][seg_mask[b, y + 1:valid_len].bool()]
            others = torch.cat([prefix, suffix], dim=0) if suffix.numel() > 0 else prefix
            if others.numel() == 0:
                continue
            pos = m_t[b, y]
            loss_b = F.relu(0.05 - (pos - others)).mean()
            losses.append(loss_b)
        if len(losses) == 0:
            return m_t.new_tensor(0.0)
        return torch.stack(losses).mean()

    def probe_loss(self, probe_pred: torch.Tensor, session_stats: torch.Tensor) -> torch.Tensor:
        """
        监督 z_fat 编码会话状态。
        probe_pred:   [B, 2]  模型预测
        session_stats:[B, d_s] 会话统计特征（至少8维）
        targets:
          [:, 0] = log(depth+1) / log(51)                归一化 session 深度
          [:, 1] = clamp(recent_sim_count / 5.0, 0, 1)   归一化近期相似内容数
        """
        if probe_pred is None or session_stats is None or session_stats.size(-1) < 7:
            return torch.tensor(0.0, device=probe_pred.device if probe_pred is not None else 'cpu')
        stats = session_stats.float()
        depth_norm = (torch.log1p(stats[:, 0].clamp(min=0.0)) / math.log1p(50.0)).clamp(0.0, 1.0)
        sim_norm   = (stats[:, 6].clamp(min=0.0) / 5.0).clamp(0.0, 1.0)
        target = torch.stack([depth_norm, sim_norm], dim=-1)  # [B, 2]
        return F.mse_loss(probe_pred, target)

    def exact_stop_peak_loss(self, outputs: dict, y_stop: torch.Tensor, is_censor: torch.Tensor, seg_mask: torch.Tensor):
        p_stop = outputs["p_stop"]
        if p_stop.dim() == 3:
            p_stop = p_stop.squeeze(-1)
        lambda_logit = outputs.get("lambda_logit", None)
        if lambda_logit is not None and lambda_logit.dim() == 3:
            lambda_logit = lambda_logit.squeeze(-1)
        losses = []
        for b in range(p_stop.size(0)):
            if int(is_censor[b].item()) == 1:
                continue
            valid_len = int(seg_mask[b].sum().item())
            if valid_len <= 1:
                continue
            y = int(y_stop[b].item())
            y = max(0, min(y, valid_len - 1))
            dist = p_stop[b, :valid_len]
            dist = dist / dist.sum().clamp(min=1e-8)

            front = dist[0:1].clamp(min=1e-6, max=1.0 - 1e-6)
            front_penalty = dist.new_tensor(0.0)
            if y > 0:
                front_target = 0.03 if y >= 2 else 0.08
                front_penalty = F.binary_cross_entropy(front, torch.full_like(front, front_target))

            if lambda_logit is not None:
                logits = lambda_logit[b, :valid_len]
                log_probs = F.log_softmax(logits, dim=-1)
                target = torch.zeros_like(log_probs)
                target[y] = 0.70
                if y > 0:
                    target[y - 1] += 0.15
                if y + 1 < valid_len:
                    target[y + 1] += 0.15
                target = target / target.sum().clamp(min=1e-8)
                pos_ce = -(target * log_probs).sum()
                sample_weight = 1.0 if y == 0 else (1.2 if y == 1 else 1.5)
                losses.append(sample_weight * (pos_ce + 0.75 * front_penalty))
            else:
                positions = torch.arange(valid_len, device=dist.device, dtype=dist.dtype)
                sigma = 0.8
                target = torch.exp(-0.5 * ((positions - float(y)) / sigma) ** 2)
                target = target / target.sum().clamp(min=1e-8)
                kl = F.kl_div(torch.log(dist.clamp(min=1e-8)), target, reduction="batchmean")
                losses.append(kl + front_penalty)
        if len(losses) == 0:
            return p_stop.new_tensor(0.0)
        return torch.stack(losses).mean()

    def forward(
        self,
        outputs: dict,
        y_stop: torch.Tensor,
        is_censor: torch.Tensor,
        behavior_type: torch.Tensor,
        seg_mask: torch.Tensor,
        session_stats: torch.Tensor = None,
    ):
        l_surv     = self.survival_loss(outputs["lambda_t"], y_stop, is_censor, seg_mask)
        l_type     = self.type_loss(outputs["type_logits"], behavior_type)
        l_pair     = self.pair_loss(outputs["s_t"], y_stop, is_censor, seg_mask)
        l_mismatch = self.mismatch_peak_loss(outputs["m_t"], y_stop, is_censor, seg_mask)
        l_probe    = self.probe_loss(outputs.get("probe_pred"), session_stats)
        self._cached_lambda_t = outputs["lambda_t"]
        l_exact    = self.exact_stop_peak_loss(outputs, y_stop, is_censor, seg_mask)
        self._cached_lambda_t = None

        total = (
            l_surv
            + self.alpha_type     * l_type
            + self.beta_pair      * l_pair
            + self.gamma_mismatch * l_mismatch
            + self.probe_weight   * l_probe
            + self.gamma_exact_stop * l_exact
        )
        return total, {
            "loss_total":      float(total.detach().cpu()),
            "loss_survival":   float(l_surv.detach().cpu()),
            "loss_type":       float(l_type.detach().cpu()),
            "loss_pair":       float(l_pair.detach().cpu()),
            "loss_mismatch":   float(l_mismatch.detach().cpu()),
            "loss_fatigue":    float(l_probe.detach().cpu()),
            "loss_exact_stop": float(l_exact.detach().cpu()),
        }
