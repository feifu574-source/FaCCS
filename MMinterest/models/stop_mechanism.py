import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_scalar_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        x = x.squeeze(-1)
    denom = mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x * mask.float()).sum(dim=1, keepdim=True) / denom


def masked_feature_standardize(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * mask_f).sum(dim=1, keepdim=True) / denom
    var = (((x - mean) ** 2) * mask_f).sum(dim=1, keepdim=True) / denom
    x_norm = (x - mean) / torch.sqrt(var + 1e-6)
    return x_norm * mask_f


# =========================================================
# 工具函数：由有效段 mask 生成 progress bucket
# ---------------------------------------------------------
# 说明：
# 1) b_t 是“当前段位于哪个进度阶段”的条件变量，不是停止机制本身。
# 2) 我们按之前讨论的最终版本，把 bucket 主要放在偏差调制层使用，
#    不提前深度揉进 mismatch / fatigue 头。
# 3) 这里基于有效段长度做相对进度分桶；padding 段会被 mask 掉。
# =========================================================
class ProgressBucketizer(nn.Module):
    def __init__(self, num_buckets: int):
        super().__init__()
        assert num_buckets >= 2
        self.num_buckets = num_buckets

    def forward(self, seg_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seg_mask: [B, T], 1/True 表示真实存在的 segment，0/False 表示 padding
        Returns:
            bucket_ids: [B, T], long
        """
        device = seg_mask.device
        seg_mask = seg_mask.long()
        B, T = seg_mask.shape

        valid_len = seg_mask.sum(dim=1).clamp(min=1)  # [B]
        # 每个有效段的“已观看相对进度”，取值约在 (0, 1]
        pos_index = torch.cumsum(seg_mask, dim=1)  # padding 后保持不增
        rel_pos = pos_index.float() / valid_len.unsqueeze(1).float()  # [B, T]

        # 将相对进度映射到 [0, num_buckets-1]
        bucket_ids = torch.clamp(
            torch.floor(rel_pos * self.num_buckets).long(),
            min=0,
            max=self.num_buckets - 1,
        )

        # 对于 padding 段，bucket 先置 0，后续统一用 seg_mask 屏蔽
        bucket_ids = bucket_ids * seg_mask
        return bucket_ids


class StableProgressBucketizer(nn.Module):
    def __init__(self, num_buckets: int):
        super().__init__()
        assert num_buckets >= 2
        self.num_buckets = num_buckets

    def forward(self, seg_mask: torch.Tensor) -> torch.Tensor:
        seg_mask = seg_mask.long()
        valid_len = seg_mask.sum(dim=1).clamp(min=1)

        # Zero-based progress so the first valid segment always lands in bucket 0.
        pos_index = (torch.cumsum(seg_mask, dim=1) - 1).clamp(min=0)
        denom = (valid_len - 1).clamp(min=1).unsqueeze(1).float()
        rel_pos = pos_index.float() / denom

        bucket_ids = torch.clamp(
            torch.floor(rel_pos * self.num_buckets).long(),
            min=0,
            max=self.num_buckets - 1,
        )
        bucket_ids = bucket_ids * seg_mask
        return bucket_ids


# =========================================================
# 模块1：Mismatch Head
# ---------------------------------------------------------
# 输入：h_seg [B, T, d]
# 输出：m_t [B, T, 1]
# 含义：当前段由“内容不匹配”驱动的机制强度
# 说明：
# - 这里只吃 h_t，不额外拼 c_t，也不提前拼 bucket。
# - 因为 h_t 已经是“历史内容状态 × 当前段内容”的交互表示。
# =========================================================
class MismatchHead(nn.Module):
    def __init__(self, d_model: int, cue_dim: int = 6, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        assert cue_dim >= 6
        self.content_net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.base_bias = nn.Parameter(torch.tensor(0.05))
        self.semantic_proj = nn.Linear(3, 1, bias=False)
        self.surprise_proj = nn.Linear(3, 1, bias=False)
        self.content_scale = nn.Parameter(torch.tensor(0.12))
        self.surprise_scale = nn.Parameter(torch.tensor(0.65))

        last_mis = None
        for module in reversed(list(self.content_net)):
            if isinstance(module, nn.Linear):
                last_mis = module
                break
        if last_mis is not None:
            nn.init.xavier_uniform_(last_mis.weight, gain=0.05)
            nn.init.constant_(last_mis.bias, 0.0)

        sem_w = torch.tensor([[0.8, 0.8, 0.6]], dtype=torch.float32)
        sur_w = torch.tensor([[0.35, 0.9, 0.7]], dtype=torch.float32)
        with torch.no_grad():
            self.semantic_proj.weight.copy_(sem_w)
            self.surprise_proj.weight.copy_(sur_w)

    def forward(self, h_seg: torch.Tensor, mismatch_cues: torch.Tensor, seg_mask: torch.Tensor):
        cue_norm = masked_feature_standardize(mismatch_cues, seg_mask)
        sem_cues = torch.cat([cue_norm[..., 0:2], cue_norm[..., 3:4]], dim=-1)
        sur_cues = torch.cat([cue_norm[..., 2:3], cue_norm[..., 4:6]], dim=-1)
        sem_score = self.semantic_proj(sem_cues)
        sur_score = self.surprise_scale * self.surprise_proj(sur_cues)
        content_res = torch.tanh(self.content_net(h_seg))
        content_res = masked_feature_standardize(content_res, seg_mask)
        content_score = self.content_scale * content_res
        m_raw = self.base_bias + sem_score + sur_score + content_score
        m_t = 1.5 * torch.tanh(m_raw / 1.5)

        # Content mismatch should need a small amount of observation budget.
        # Suppress only early positive spikes; keep negative evidence intact.
        pos_index = (torch.cumsum(seg_mask.long(), dim=1) - 1).clamp(min=0).float()
        obs_gain = torch.sigmoid((pos_index - 1.0) / 0.8).unsqueeze(-1)
        m_t = torch.where(m_t > 0, m_t * obs_gain, m_t)

        mask_f = seg_mask.unsqueeze(-1).to(m_t.dtype)
        m_t = m_t * mask_f
        sem_score = sem_score * mask_f
        sur_score = sur_score * mask_f
        content_score = content_score * mask_f
        return {
            "m_t": m_t,
            "m_sem_t": sem_score,
            "m_sur_t": sur_score,
            "m_content_t": content_score,
        }


# =========================================================
# 模块2：Fatigue Head（简化版）
# ---------------------------------------------------------
# 输入：z_fat [B, d_fat]
# 输出：f [B, 1]  会话级疲劳标量
# 说明：
# - 单路 MLP，移除 binge/repeat 双路设计。
# - 初始化 bias=0，让疲劳从零开始学习，不预设偏置方向。
# - f 作为会话级常量广播至所有段，与 m_t 并行相加。
# =========================================================
class FatigueHead(nn.Module):
    def __init__(self, d_fat: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_fat),
            nn.Linear(d_fat, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        nn.init.constant_(self.net[-1].bias, 0.0)

    def forward(self, z_fat: torch.Tensor) -> torch.Tensor:
        “””
        z_fat: [B, d_fat]
        returns f: [B, 1]
        “””
        return self.net(z_fat)


# =========================================================
# 模块3：Position Bias
# ---------------------------------------------------------
# 输入：bucket_ids [B, T]
# 输出：p_t [B, T, 1]
# 含义：仅由 progress/position 位置引起的位置偏差
# 说明：
# - b_t 是条件变量；p_t 是学出来的位置效应。
# - 这里单独保留 position bias，和 duration bias 概念分开。
# =========================================================
class PositionBias(nn.Module):
    def __init__(self, num_buckets: int):
        super().__init__()
        self.pos_table = nn.Embedding(num_buckets, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.constant_(self.pos_table.weight, 0.0)

    def forward(self, bucket_ids: torch.Tensor, seg_mask: torch.Tensor):
        p_t = self.pos_table(bucket_ids)
        p_t = p_t * seg_mask.unsqueeze(-1).to(p_t.dtype)
        return p_t


# =========================================================
# 模块6：Duration Bias
# ---------------------------------------------------------
# 输入：progress embedding e_prog, 视频时长 duration
# 输出：d_t [B, T, 1]
# 含义：当前位置在当前视频总长度条件下的时长偏差修正
# 说明：
# - 这里显式把“位置偏差”和“时长偏差”拆开。
# - d_t 依赖 (b_t, D)，而 p_t 只依赖 b_t。
# =========================================================
class DurationBias(nn.Module):
    def __init__(self, num_buckets: int, slope_init_std: float = 0.10):
        super().__init__()
        self.dur_slope = nn.Embedding(num_buckets, 1)
        self.dur_bias = nn.Embedding(num_buckets, 1)
        self.slope_init_std = slope_init_std
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.dur_slope.weight, mean=0.0, std=self.slope_init_std)
        nn.init.constant_(self.dur_bias.weight, 0.0)

    def _normalize_log_duration(self, duration: torch.Tensor, max_segments: int) -> torch.Tensor:
        if duration.dim() == 1:
            duration = duration.unsqueeze(-1)
        duration = duration.float()
        denom = max(math.log1p(float(max_segments)), 1e-6)
        dur_norm = torch.log1p(duration.clamp(min=1.0)) / denom
        return dur_norm * 2.0 - 1.0

    def forward(self, bucket_ids: torch.Tensor, duration: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        dur_norm = self._normalize_log_duration(duration, seg_mask.size(1))  # [B, 1]
        slope = self.dur_slope(bucket_ids)  # [B, T, 1]
        bias = self.dur_bias(bucket_ids)    # [B, T, 1]
        d_t = slope * dur_norm.unsqueeze(1) + bias
        d_t = d_t * seg_mask.unsqueeze(-1).to(d_t.dtype)
        return d_t


# =========================================================
# 模块7：Exploration Bias
# ---------------------------------------------------------
# 输入：bucket_ids [B, T]
# 输出：e_t [B, T, 1]
# 含义：前几段“先试着看几秒”的探索偏差
# 说明：
# - 这里只依赖进度位置，不额外引入新的内容定义。
# =========================================================
class ExplorationBias(nn.Module):
    def __init__(self, num_buckets: int):
        super().__init__()
        self.exp_bias_table = nn.Embedding(num_buckets, 1)
        self.num_buckets = num_buckets
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_exp = torch.zeros(self.num_buckets, 1)
        if self.num_buckets >= 1:
            init_exp[0] = -0.60
        if self.num_buckets >= 2:
            init_exp[1] = -0.35
        if self.num_buckets >= 3:
            init_exp[2] = -0.15
        with torch.no_grad():
            self.exp_bias_table.weight.copy_(init_exp)

    def forward(self, bucket_ids: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        e_t = self.exp_bias_table(bucket_ids)
        e_t = e_t * seg_mask.unsqueeze(-1).to(e_t.dtype)
        return e_t


# =========================================================
# 模块8：偏差调制层
# ---------------------------------------------------------
# 输入：
#   s_t      [B, T, 1]   机制融合强度
#   bucket   [B, T]      progress bucket
#   duration [B, 1]
#   seg_mask [B, T]
# 输出：
#   lambda_t [B, T, 1]   最终 stop hazard
#   p_t, d_t, e_t        三个偏差分量
# =========================================================
class BiasModulationLayer(nn.Module):
    def __init__(
        self,
        num_buckets: int,
    ):
        super().__init__()
        self.position_bias = PositionBias(num_buckets=num_buckets)
        self.duration_bias = DurationBias(num_buckets=num_buckets)
        self.exploration_bias = ExplorationBias(num_buckets=num_buckets)

    def forward(self, s_t: torch.Tensor, bucket_ids: torch.Tensor, duration: torch.Tensor, seg_mask: torch.Tensor):
        p_t = self.position_bias(bucket_ids, seg_mask)
        d_t = self.duration_bias(bucket_ids, duration, seg_mask)
        e_t = self.exploration_bias(bucket_ids, seg_mask)

        lambda_logit = s_t + p_t + d_t + e_t
        lambda_t = torch.sigmoid(lambda_logit)
        lambda_t = lambda_t * seg_mask.unsqueeze(-1).to(lambda_t.dtype)
        return {
            "lambda_logit": lambda_logit,
            "lambda_t": lambda_t,
            "p_t": p_t,
            "d_t": d_t,
            "e_t": e_t,
            "bucket_ids": bucket_ids,
        }

# =========================================================
# 完整停止机制层（并行双路版）
# ---------------------------------------------------------
# 内容路径：h_seg -> MismatchHead -> m_t  [B, T, 1]
# 疲劳路径：z_fat -> FatigueHead  -> f    [B, 1]
# 融合：    s_t = m_t + f（广播）
# 偏差：    bias_layer(s_t) -> lambda_t
# =========================================================
class StopMechanismModel(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_fat: int,
        num_buckets: int = 8,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.bucketizer = StableProgressBucketizer(num_buckets=num_buckets)
        self.mismatch_head = MismatchHead(
            d_model=d_model,
            cue_dim=6,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        self.fatigue_head = FatigueHead(
            d_fat=d_fat,
            hidden_dim=max(32, head_hidden_dim // 2),
            dropout=dropout,
        )
        self.bias_layer = BiasModulationLayer(num_buckets=num_buckets)

    def forward(
        self,
        h_seg: torch.Tensor,
        mismatch_cues: torch.Tensor,
        z_fat: torch.Tensor,
        seg_mask: torch.Tensor,
        duration: torch.Tensor,
        bucket_ids: torch.Tensor = None,
    ):
        """
        Args:
            h_seg:        [B, T, d_model]  内容头输出的用户-片段交互状态
            mismatch_cues:[B, T, 6]        内容头输出的辅助线索
            z_fat:        [B, d_fat]       疲劳状态模块输出的会话级疲劳状态
            seg_mask:     [B, T]           有效段 mask
            duration:     [B] or [B, 1]   视频时长（段数）
            bucket_ids:   [B, T] optional  若外部已算好 bucket 可直接传入
        Returns:
            dict 含 m_t, f, s_t, p_t, d_t, e_t, lambda_logit, lambda_t, bucket_ids
        """
        if bucket_ids is None:
            bucket_ids = self.bucketizer(seg_mask)

        # 内容路径：段级不匹配强度
        mismatch_out = self.mismatch_head(h_seg, mismatch_cues, seg_mask)
        m_t = mismatch_out["m_t"]                        # [B, T, 1]

        # 疲劳路径：会话级疲劳标量，广播至所有段
        f = self.fatigue_head(z_fat)                     # [B, 1]
        f_expanded = f.unsqueeze(1)                      # [B, 1, 1]

        # 并行相加：s_t = m_t + f（疲劳不依赖段位置，均匀偏移 hazard）
        s_t = m_t + f_expanded                           # [B, T, 1]

        # 偏差调制：引入位置/时长/探索偏差
        bias_out = self.bias_layer(
            s_t=s_t,
            bucket_ids=bucket_ids,
            duration=duration,
            seg_mask=seg_mask,
        )

        return {
            "m_t":          m_t,
            "m_sem_t":      mismatch_out["m_sem_t"],
            "m_sur_t":      mismatch_out["m_sur_t"],
            "m_content_t":  mismatch_out["m_content_t"],
            "f":            f,                           # 会话级疲劳标量 [B, 1]
            "s_t":          s_t,                         # 融合后 stop drive [B, T, 1]
            "p_t":          bias_out["p_t"],
            "d_t":          bias_out["d_t"],
            "e_t":          bias_out["e_t"],
            "lambda_logit": bias_out["lambda_logit"],
            "lambda_t":     bias_out["lambda_t"],
            "bucket_ids":   bias_out["bucket_ids"],
        }


# =========================================================
# 可选辅助函数：由 hazard 解码 stop probability
# ---------------------------------------------------------
# 说明：
# - 这不是 BCE 式逐段独立分类。
# - 按我们最终版本，stop probability 应由 survival 过程解码。
# =========================================================
def decode_stop_probability(lambda_t: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
    """
    Args:
        lambda_t: [B, T, 1] or [B, T]
        seg_mask: [B, T]
    Returns:
        p_stop: [B, T]
    """
    if lambda_t.dim() == 3:
        lambda_t = lambda_t.squeeze(-1)

    seg_mask = seg_mask.float()
    lambda_t = lambda_t * seg_mask

    # survival prefix: S_t = prod_{j < t} (1 - lambda_j)
    one_minus = 1.0 - lambda_t
    # 在最前面补一个 1，用于表示 t=0 之前的 survival
    prefix = torch.cumprod(one_minus + (1.0 - seg_mask), dim=1)
    prefix_shift = torch.cat([torch.ones_like(prefix[:, :1]), prefix[:, :-1]], dim=1)

    p_stop = prefix_shift * lambda_t
    p_stop = p_stop * seg_mask
    return p_stop
