
import os
import json
import math
import random
import csv
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from FacCCS_dataloader import BaseReaderSegMM, FrameDatasetSegMM, DataCollator
from main_model import ShortVideoStopMainModel, StopLoss


@dataclass
class Config:
    # ---------- data ----------
    data_path: str = 'SegMM_full/'
    batch_size: int = 64
    num_workers: int = 0
    max_train_batches: int = 0
    max_eval_batches: int = 0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_path: str = './checkpoints_faccs_v2'

    # ---------- model ----------
    feat_dim: int = 1024
    d_model: int = 512
    n_clusters: int = 500
    history_len: int = 50
    num_interests: int = 4
    session_dim: int = 8
    d_fat: int = 64
    num_buckets: int = 8
    dropout: float = 0.2
    use_session_split_for_fatigue: bool = False
    use_similarity_fatigue: bool = True
    fatigue_max_scale: float = 0.0

    # ---------- optimization ----------
    epochs: int = 50
    lr: float = 5e-5
    weight_decay: float = 5e-5
    grad_clip: float = 5.0

    # warmup: 让内容/疲劳分支不要在前几轮过快锁死
    warmup_epochs: int = 2

    # plateau scheduler
    lr_factor: float = 0.7
    lr_patience: int = 8
    min_lr: float = 1e-6

    # early stop: 给 scheduler 降学习率后留足观察空间
    monitor: str = 'NDCG@5'
    early_stop_patience: int = 12
    min_delta: float = 5e-4

    # loss weights
    alpha_type: float = 0.05
    beta_pair: float = 0.05
    gamma_mismatch: float = 0.05
    gamma_fatigue: float = 0.0
    gamma_exact_stop: float = 0.02
    fatigue_warmup_epochs: int = 0
    probe_weight: float = 0.05

    # eval / debug
    threshold: float = 0.3
    topk_permutation: int = 1
    csv_float_digits: int = 6
    debug_first_k_segments: int = 5
    seed: int = 2024


def set_seed(seed: int = 2024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_mapping_and_memmap(cfg: Config):
    mapping_candidates = [
        os.path.join('data', 'SegMM_photoidframeid2lineid.json'),
        os.path.join('SegMM', 'SegMM_photoidframeid2lineid.json'),
        'SegMM_photoidframeid2lineid.json',
    ]
    mapping_path = next((p for p in mapping_candidates if os.path.exists(p)), None)
    if mapping_path is None:
        raise FileNotFoundError('Cannot find SegMM_photoidframeid2lineid.json')
    with open(mapping_path, 'r', encoding='utf-8') as f:
        lineid_map = json.load(f)

    feat_candidates = [
        os.path.join('data', 'SegMM_feat_memmap.dat'),
        os.path.join('SegMM', 'SegMM_feat_memmap.dat'),
        'SegMM_feat_memmap.dat',
    ]
    feat_path = next((p for p in feat_candidates if os.path.exists(p)), None)
    if feat_path is None:
        raise FileNotFoundError('Cannot find SegMM feature memmap')

    feat_memmap = np.memmap(feat_path, dtype='float64', mode='r')
    if feat_memmap.size % cfg.feat_dim != 0:
        raise ValueError(f'memmap size {feat_memmap.size} not divisible by feat_dim={cfg.feat_dim}')
    feat_memmap = feat_memmap.reshape(feat_memmap.size // cfg.feat_dim, cfg.feat_dim)
    return lineid_map, feat_memmap


def build_reader(cfg: Config):
    args = type('', (), {})()
    args.path = cfg.data_path
    args.sep = '\t'
    args.data = 'inter'
    args.dict_path = 'user_input_dict.json'
    args.segment_count_dict_path = 'user_history_segment_counts_dict.json'
    args.history_max = cfg.history_len
    args.use_session_split_for_fatigue = cfg.use_session_split_for_fatigue
    args.use_similarity_fatigue = cfg.use_similarity_fatigue
    return BaseReaderSegMM(args)


def build_dataloader(cfg: Config, phase: str, reader, lineid_map, feat_memmap):
    dataset = FrameDatasetSegMM(
        corpus=reader,
        lineid_map=lineid_map,
        feat_memmap=feat_memmap,
        phase=phase,
        shuffle=(phase == 'train'),
        verbose=False,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        collate_fn=DataCollator(),
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_model(cfg: Config):
    model = ShortVideoStopMainModel(
        seg_in_dim=cfg.feat_dim,
        hist_in_dim=cfg.feat_dim,
        d_model=cfg.d_model,
        n_clusters=cfg.n_clusters,
        history_len=cfg.history_len,
        num_interests=cfg.num_interests,
        session_dim=cfg.session_dim,
        d_fat=cfg.d_fat,
        num_buckets=cfg.num_buckets,
        dropout=cfg.dropout,
    ).to(cfg.device)
    criterion = StopLoss(
        alpha_type=cfg.alpha_type,
        beta_pair=cfg.beta_pair,
        gamma_mismatch=cfg.gamma_mismatch,
        gamma_fatigue=cfg.gamma_fatigue,
        gamma_exact_stop=cfg.gamma_exact_stop,
        probe_weight=cfg.probe_weight,
    )
    return model, criterion


def move_to_device(batch: Dict, device: str):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def forward_model(model, batch):
    return model(
        X_cur=batch['photo'].float(),
        C_cur=batch['photo_cid'].long(),
        m_seg=batch['photo_mask'].bool(),
        X_hist_seg=batch['user'].float(),
        C_hist_seg=batch['user_cid'].long(),
        m_hist_seg=batch['user_mask'].bool(),
        history_segment_counts=batch['history_segment_counts'].long(),
        history_item_mask=batch['history_mask'].bool(),
        session_stats=batch['session_stats'].float(),
        duration=batch['duration'].float(),
    )


def update_warmup_lr(optimizer, base_lr: float, epoch: int, warmup_epochs: int):
    if warmup_epochs <= 0:
        return
    if epoch <= warmup_epochs:
        lr = base_lr * epoch / warmup_epochs
        for pg in optimizer.param_groups:
            pg['lr'] = lr


def compute_fatigue_warmup_scale(epoch: int, warmup_epochs: int, start_scale: float = 0.2) -> float:
    if warmup_epochs <= 1:
        return 1.0
    start_scale = float(min(max(start_scale, 0.0), 1.0))
    progress = min(1.0, max(0.0, float(epoch - 1) / float(warmup_epochs - 1)))
    return start_scale + (1.0 - start_scale) * progress


def round_float(value, digits: int):
    if isinstance(value, float):
        return round(value, digits)
    return value


def round_row_values(row: Dict, digits: int) -> Dict:
    return {k: round_float(v, digits) for k, v in row.items()}


def append_csv(path: str, row: Dict, write_header: bool = False):
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def is_better(cur: float, best: float, min_delta: float) -> bool:
    return cur > best + min_delta


def dcg_at_rank(rank: int) -> float:
    return 1.0 / math.log2(rank + 2)


def binary_auc(labels: np.ndarray, scores: np.ndarray):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)


def decode_watch_probs(lambda_t: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
    if lambda_t.dim() == 3:
        lambda_t = lambda_t.squeeze(-1)
    seg_mask_f = seg_mask.float()
    lambda_t = lambda_t * seg_mask_f
    watch_prob = torch.cumprod(1.0 - lambda_t + (1.0 - seg_mask_f), dim=1)
    return watch_prob * seg_mask_f


def rank_true_leave_position(
    continue_prob: np.ndarray,
    true_view_len: int,
    valid_len: int,
    permutation: int,
):
    if valid_len <= 0 or true_view_len < 0 or true_view_len >= valid_len:
        return None

    scores = np.asarray(continue_prob[:valid_len], dtype=np.float64)
    if permutation:
        permuted_indices = np.random.permutation(valid_len)
        predictions = scores[permuted_indices]
        sorted_indices = np.argsort(predictions)
        target_index = int(np.argwhere(permuted_indices == true_view_len)[0, 0])
        gt_rank = int(np.argmax(sorted_indices == target_index) + 1)
    else:
        sorted_indices = np.argsort(scores)
        gt_rank = int(np.argmax(sorted_indices == true_view_len) + 1)
    return gt_rank


def init_eval_meter() -> Dict[str, List]:
    return {
        # paper-aligned ranking metrics
        'HR@1': [], 'HR@5': [], 'HR@10': [],
        'NDCG@5': [], 'NDCG@10': [],
        # auxiliary metrics
        'JaccardSim': [], 'ProbAUC': [],
        'LeaveCTR': [], 'LeaveCTR_view': [],
        'view_lengths': [], 'pred_lengths': [], 'argmax_lengths': [], 'duration_lengths': [],
        # debug means
        'lambda_curve_sum': None,
        'p_curve_sum': None,
        'd_curve_sum': None,
        'e_curve_sum': None,
        'm_curve_sum': None,
        'g_curve_sum': None,
        's_curve_sum': None,
        'curve_count': 0,
        'curve_den_sum': None,
        'm_sum': 0.0,
        'm_sem_sum': 0.0,
        'm_sur_sum': 0.0,
        'm_content_sum': 0.0,
        'm_abs_sum': 0.0,
        'm_sem_abs_sum': 0.0,
        'm_sur_abs_sum': 0.0,
        'm_content_abs_sum': 0.0,
        'fatigue_res_abs_sum': 0.0,
        'p_abs_sum': 0.0,
        'd_abs_sum': 0.0,
        'e_abs_sum': 0.0,
        'g_sum': 0.0,
        's_sum': 0.0,
        'seg_value_count': 0.0,
        'f_sum': 0.0,
        'f_binge_sum': 0.0,
        'f_repeat_sum': 0.0,
        'f_sq_sum': 0.0,
        'f_count': 0,
    }


def update_eval_meter(
    meter: Dict[str, List],
    outputs: Dict,
    batch: Dict,
    threshold: float,
    topk_permutation: int,
):
    lambda_t = outputs['lambda_t']
    if lambda_t.dim() == 3:
        lambda_t = lambda_t.squeeze(-1)

    p_stop = outputs['p_stop']
    if p_stop.dim() == 3:
        p_stop = p_stop.squeeze(-1)

    # bias terms from model
    p_t = outputs['p_t']
    d_t = outputs['d_t']
    e_t = outputs['e_t']
    m_t = outputs['m_t']
    m_sem_t = outputs.get('m_sem_t', outputs['m_t'])
    m_sur_t = outputs.get('m_sur_t', torch.zeros_like(outputs['m_t']))
    m_content_t = outputs.get('m_content_t', torch.zeros_like(outputs['m_t']))
    g_t = torch.zeros_like(m_t)   # gate 已移除，用零占位
    s_t = outputs['s_t']
    f = outputs['f']
    if p_t.dim() == 3:
        p_t = p_t.squeeze(-1)
    if d_t.dim() == 3:
        d_t = d_t.squeeze(-1)
    if e_t.dim() == 3:
        e_t = e_t.squeeze(-1)
    if m_t.dim() == 3:
        m_t = m_t.squeeze(-1)
    if m_sem_t.dim() == 3:
        m_sem_t = m_sem_t.squeeze(-1)
    if m_sur_t.dim() == 3:
        m_sur_t = m_sur_t.squeeze(-1)
    if m_content_t.dim() == 3:
        m_content_t = m_content_t.squeeze(-1)
    if g_t.dim() == 3:
        g_t = g_t.squeeze(-1)
    if s_t.dim() == 3:
        s_t = s_t.squeeze(-1)
    if f.dim() > 1:
        f = f.squeeze(-1)

    seg_mask = batch['photo_mask'].bool()
    label = batch['label']
    watch_prob = decode_watch_probs(lambda_t, seg_mask)
    eval_stop = p_stop
    B, T = watch_prob.shape
    fatigue_res = s_t - m_t

    # aggregate segment curves for debug
    mask_f = seg_mask.float()
    for curve_name, curve_tensor in [
        ('lambda_curve_sum', lambda_t),
        ('p_curve_sum', p_t),
        ('d_curve_sum', d_t),
        ('e_curve_sum', e_t),
        ('m_curve_sum', m_t),
        ('g_curve_sum', g_t),
        ('s_curve_sum', s_t),
    ]:
        curve_sum = (curve_tensor * mask_f).sum(dim=0).detach().cpu().numpy()
        if meter[curve_name] is None:
            meter[curve_name] = curve_sum
        else:
            meter[curve_name] += curve_sum
    meter['curve_count'] += int(mask_f.sum(dim=0).gt(0).sum().item())  # not used directly; keep for sanity
    meter['m_sum'] += float((m_t * mask_f).sum().item())
    meter['m_sem_sum'] += float((m_sem_t * mask_f).sum().item())
    meter['m_sur_sum'] += float((m_sur_t * mask_f).sum().item())
    meter['m_content_sum'] += float((m_content_t * mask_f).sum().item())
    meter['m_abs_sum'] += float((m_t.abs() * mask_f).sum().item())
    meter['m_sem_abs_sum'] += float((m_sem_t.abs() * mask_f).sum().item())
    meter['m_sur_abs_sum'] += float((m_sur_t.abs() * mask_f).sum().item())
    meter['m_content_abs_sum'] += float((m_content_t.abs() * mask_f).sum().item())
    meter['fatigue_res_abs_sum'] += float((fatigue_res.abs() * mask_f).sum().item())
    meter['p_abs_sum'] += float((p_t.abs() * mask_f).sum().item())
    meter['d_abs_sum'] += float((d_t.abs() * mask_f).sum().item())
    meter['e_abs_sum'] += float((e_t.abs() * mask_f).sum().item())
    meter['g_sum'] += float((g_t * mask_f).sum().item())
    meter['s_sum'] += float((s_t * mask_f).sum().item())
    meter['seg_value_count'] += float(mask_f.sum().item())
    meter['f_sum'] += float(f.sum().item())
    meter['f_sq_sum'] += float((f ** 2).sum().item())
    meter['f_count'] += int(f.numel())

    # need per-position denominator to compute mean curves
    if meter['curve_den_sum'] is None:
        meter['curve_den_sum'] = mask_f.sum(dim=0).detach().cpu().numpy()
    else:
        meter['curve_den_sum'] += mask_f.sum(dim=0).detach().cpu().numpy()

    for b in range(B):
        valid_len = int(seg_mask[b].sum().item())
        if valid_len <= 0:
            continue

        gt_seq = label[b, :valid_len].detach().cpu().numpy()
        gt_view_mask = (gt_seq == 1)
        true_view_len = int(gt_view_mask.sum())

        cur_watch_prob = watch_prob[b, :valid_len].detach().cpu().numpy()
        cur_continue_prob = (1.0 - lambda_t[b, :valid_len]).detach().cpu().numpy()
        cur_pred_view = (cur_watch_prob > threshold).astype(np.int64)
        pred_view_len = int(cur_pred_view.sum())
        argmax_stop = int(eval_stop[b, :valid_len].detach().cpu().numpy().argmax())

        meter['view_lengths'].append(true_view_len)
        meter['pred_lengths'].append(pred_view_len)
        meter['argmax_lengths'].append(argmax_stop)
        meter['duration_lengths'].append(valid_len)

        gt_view_int = gt_view_mask.astype(np.int64)
        union = np.logical_or(gt_view_int == 1, cur_pred_view == 1).sum()
        inter = np.logical_and(gt_view_int == 1, cur_pred_view == 1).sum()
        meter['JaccardSim'].append(float(inter / union) if union > 0 else 1.0)

        auc = binary_auc(gt_view_int, cur_watch_prob)
        if auc is not None:
            meter['ProbAUC'].append(auc)

        leave_length_prob = np.zeros((valid_len + 1,), dtype=np.float64)
        leave_length_prob[:valid_len] = eval_stop[b, :valid_len].detach().cpu().numpy()
        leave_length_prob[valid_len] = float(cur_watch_prob[valid_len - 1])

        meter['LeaveCTR'].append(float(leave_length_prob[true_view_len]))
        if true_view_len > 0:
            meter['LeaveCTR_view'].append(float(cur_watch_prob[:true_view_len].mean()))
        else:
            meter['LeaveCTR_view'].append(1.0)

        gt_rank = rank_true_leave_position(
            continue_prob=cur_continue_prob,
            true_view_len=true_view_len,
            valid_len=valid_len,
            permutation=topk_permutation,
        )
        if gt_rank is not None:
            for k in (1, 5, 10):
                hit = float(gt_rank <= k)
                meter[f'HR@{k}'].append(hit)
                if k in (5, 10):
                    meter[f'NDCG@{k}'].append(hit * dcg_at_rank(gt_rank - 1))


def finalize_eval_meter(meter: Dict[str, List]) -> Dict[str, float]:
    metrics = {}
    view_lengths = np.array(meter['view_lengths'], dtype=np.float32)
    pred_lengths = np.array(meter['pred_lengths'], dtype=np.float32)
    argmax_lengths = np.array(meter['argmax_lengths'], dtype=np.float32)

    if len(view_lengths) > 0:
        mae = np.mean(np.abs(view_lengths - pred_lengths))
        hit1 = np.mean(np.abs(view_lengths - pred_lengths) <= 1)
        hit2 = np.mean(np.abs(view_lengths - pred_lengths) <= 2)
        mse = np.mean((view_lengths - pred_lengths) ** 2)
        argmax_mae = np.mean(np.abs(view_lengths - argmax_lengths))
        argmax_hit1 = np.mean(np.abs(view_lengths - argmax_lengths) <= 1)
        metrics['MAE'] = float(mae)
        metrics['Hit@1_leave'] = float(hit1)
        metrics['Hit@2_leave'] = float(hit2)
        metrics['LeaveMSE'] = float(mse)
        metrics['ExactStopMAE'] = float(argmax_mae)
        metrics['ExactStopHit@1'] = float(argmax_hit1)
        metrics['true_stop_mean'] = float(view_lengths.mean())
        metrics['pred_stop_mean'] = float(pred_lengths.mean())
        metrics['argmax_stop_mean'] = float(argmax_lengths.mean())
        metrics['true_stop_unique'] = int(len(np.unique(view_lengths)))
        metrics['pred_stop_unique'] = int(len(np.unique(pred_lengths)))
        metrics['argmax_stop_unique'] = int(len(np.unique(argmax_lengths)))
    else:
        metrics['MAE'] = 0.0
        metrics['Hit@1_leave'] = 0.0
        metrics['Hit@2_leave'] = 0.0
        metrics['LeaveMSE'] = 0.0
        metrics['ExactStopMAE'] = 0.0
        metrics['ExactStopHit@1'] = 0.0
        metrics['true_stop_mean'] = 0.0
        metrics['pred_stop_mean'] = 0.0
        metrics['argmax_stop_mean'] = 0.0
        metrics['true_stop_unique'] = 0
        metrics['pred_stop_unique'] = 0
        metrics['argmax_stop_unique'] = 0

    for key in ['JaccardSim', 'ProbAUC', 'LeaveCTR', 'LeaveCTR_view', 'HR@1', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10']:
        values = meter[key]
        metrics[key] = float(np.mean(values)) if values else 0.0

    # debug curves
    denom = meter.get('curve_den_sum', None)
    if denom is not None:
        denom = np.maximum(denom, 1.0)
        metrics['lambda_curve_mean'] = (meter['lambda_curve_sum'] / denom).tolist()
        metrics['p_curve_mean'] = (meter['p_curve_sum'] / denom).tolist()
        metrics['d_curve_mean'] = (meter['d_curve_sum'] / denom).tolist()
        metrics['e_curve_mean'] = (meter['e_curve_sum'] / denom).tolist()
        metrics['m_curve_mean'] = (meter['m_curve_sum'] / denom).tolist()
        metrics['g_curve_mean'] = (meter['g_curve_sum'] / denom).tolist()
        metrics['s_curve_mean'] = (meter['s_curve_sum'] / denom).tolist()
    else:
        metrics['lambda_curve_mean'] = []
        metrics['p_curve_mean'] = []
        metrics['d_curve_mean'] = []
        metrics['e_curve_mean'] = []
        metrics['m_curve_mean'] = []
        metrics['g_curve_mean'] = []
        metrics['s_curve_mean'] = []

    seg_value_count = max(meter.get('seg_value_count', 0.0), 1.0)
    metrics['m_mean'] = float(meter['m_sum'] / seg_value_count)
    metrics['m_sem_mean'] = float(meter['m_sem_sum'] / seg_value_count)
    metrics['m_sur_mean'] = float(meter['m_sur_sum'] / seg_value_count)
    metrics['m_content_mean'] = float(meter['m_content_sum'] / seg_value_count)
    metrics['m_abs_mean'] = float(meter['m_abs_sum'] / seg_value_count)
    metrics['m_sem_abs_mean'] = float(meter['m_sem_abs_sum'] / seg_value_count)
    metrics['m_sur_abs_mean'] = float(meter['m_sur_abs_sum'] / seg_value_count)
    metrics['m_content_abs_mean'] = float(meter['m_content_abs_sum'] / seg_value_count)
    metrics['fatigue_res_abs_mean'] = float(meter['fatigue_res_abs_sum'] / seg_value_count)
    metrics['p_abs_mean'] = float(meter['p_abs_sum'] / seg_value_count)
    metrics['d_abs_mean'] = float(meter['d_abs_sum'] / seg_value_count)
    metrics['e_abs_mean'] = float(meter['e_abs_sum'] / seg_value_count)
    metrics['g_mean'] = float(meter['g_sum'] / seg_value_count)
    metrics['s_mean'] = float(meter['s_sum'] / seg_value_count)
    f_count = meter.get('f_count', 0)
    if f_count > 0:
        f_mean = meter['f_sum'] / f_count
        f_var = max(meter['f_sq_sum'] / f_count - f_mean * f_mean, 0.0)
        metrics['f_mean'] = float(f_mean)
        metrics['f_binge_mean'] = 0.0
        metrics['f_repeat_mean'] = 0.0
        metrics['f_std'] = float(math.sqrt(f_var))
    else:
        metrics['f_mean'] = 0.0
        metrics['f_binge_mean'] = 0.0
        metrics['f_repeat_mean'] = 0.0
        metrics['f_std'] = 0.0

    metrics['view_lengths'] = meter['view_lengths']
    metrics['pred_lengths'] = meter['pred_lengths']
    metrics['argmax_lengths'] = meter['argmax_lengths']
    return metrics


def evaluate(model, criterion, loader, device: str, cfg: Config):
    model.eval()
    total_loss = 0.0
    total_logs = {
        'loss_survival': 0.0,
        'loss_type': 0.0,
        'loss_pair': 0.0,
        'loss_mismatch': 0.0,
        'loss_fatigue': 0.0,
        'loss_exact_stop': 0.0,
    }
    total_batches = 0
    eval_meter = init_eval_meter()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            batch = move_to_device(batch, device)
            outputs = forward_model(model, batch)
            loss, logs = criterion(
                outputs,
                y_stop=batch['y_stop'],
                is_censor=batch['is_censor'],
                behavior_type=batch['behavior_type'],
                seg_mask=batch['photo_mask'].bool(),
                session_stats=batch.get('session_stats'),
            )
            update_eval_meter(
                eval_meter,
                outputs,
                batch,
                threshold=cfg.threshold,
                topk_permutation=cfg.topk_permutation,
            )
            total_loss += float(loss.item())
            for k in total_logs:
                total_logs[k] += float(logs[k])
            total_batches += 1
            if cfg.max_eval_batches > 0 and batch_idx >= cfg.max_eval_batches:
                break

    n = max(total_batches, 1)
    metrics = {
        'loss': total_loss / n,
        'loss_survival': total_logs['loss_survival'] / n,
        'loss_type': total_logs['loss_type'] / n,
        'loss_pair': total_logs['loss_pair'] / n,
        'loss_mismatch': total_logs['loss_mismatch'] / n,
        'loss_fatigue': total_logs['loss_fatigue'] / n,
        'loss_exact_stop': total_logs['loss_exact_stop'] / n,
    }
    metrics.update(finalize_eval_meter(eval_meter))
    return metrics


def train_one_epoch(model, criterion, loader, optimizer, cfg: Config):
    model.train()
    total_loss = 0.0
    total_logs = {
        'loss_survival': 0.0,
        'loss_type': 0.0,
        'loss_pair': 0.0,
        'loss_mismatch': 0.0,
        'loss_fatigue': 0.0,
        'loss_exact_stop': 0.0,
    }
    total_batches = 0
    eval_meter = init_eval_meter()

    pbar = tqdm(loader, desc='train', leave=False, dynamic_ncols=True)
    for batch_idx, batch in enumerate(pbar, start=1):
        batch = move_to_device(batch, cfg.device)
        outputs = forward_model(model, batch)
        loss, logs = criterion(
            outputs,
            y_stop=batch['y_stop'],
            is_censor=batch['is_censor'],
            behavior_type=batch['behavior_type'],
            seg_mask=batch['photo_mask'].bool(),
            session_stats=batch.get('session_stats'),
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        update_eval_meter(
            eval_meter,
            outputs,
            batch,
            threshold=cfg.threshold,
            topk_permutation=cfg.topk_permutation,
        )
        total_loss += float(loss.item())
        for k in total_logs:
            total_logs[k] += float(logs[k])
        total_batches += 1

        cur_metrics = finalize_eval_meter(eval_meter)
        pbar.set_postfix(
            loss=f'{total_loss / max(total_batches, 1):.4f}',
            hr5=f'{cur_metrics["HR@5"]:.3f}',
            nd5=f'{cur_metrics["NDCG@5"]:.3f}',
            mae=f'{cur_metrics["MAE"]:.3f}',
        )
        if cfg.max_train_batches > 0 and batch_idx >= cfg.max_train_batches:
            break

    n = max(total_batches, 1)
    metrics = {
        'loss': total_loss / n,
        'loss_survival': total_logs['loss_survival'] / n,
        'loss_type': total_logs['loss_type'] / n,
        'loss_pair': total_logs['loss_pair'] / n,
        'loss_mismatch': total_logs['loss_mismatch'] / n,
        'loss_fatigue': total_logs['loss_fatigue'] / n,
        'loss_exact_stop': total_logs['loss_exact_stop'] / n,
    }
    metrics.update(finalize_eval_meter(eval_meter))
    return metrics


def save_checkpoint(path: str, model, optimizer, epoch: int, best_score: float, best_epoch: int):
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'best_score': best_score,
        'best_epoch': best_epoch,
    }, path)


def print_bias_debug(split_name: str, metrics: Dict, first_k: int = 5):
    lam = np.array(metrics.get('lambda_curve_mean', []), dtype=np.float64)
    p = np.array(metrics.get('p_curve_mean', []), dtype=np.float64)
    d = np.array(metrics.get('d_curve_mean', []), dtype=np.float64)
    e = np.array(metrics.get('e_curve_mean', []), dtype=np.float64)
    m = np.array(metrics.get('m_curve_mean', []), dtype=np.float64)
    g = np.array(metrics.get('g_curve_mean', []), dtype=np.float64)
    s = np.array(metrics.get('s_curve_mean', []), dtype=np.float64)
    if lam.size == 0:
        return
    k = min(first_k, lam.size)
    print(f'  {split_name} debug first-{k}:')
    print(f'    lambda={np.round(lam[:k], 4).tolist()}')
    print(f'    p_bias={np.round(p[:k], 4).tolist()}')
    print(f'    d_bias={np.round(d[:k], 4).tolist()}')
    print(f'    e_bias={np.round(e[:k], 4).tolist()}')
    print(f'    m_t={np.round(m[:k], 4).tolist()}')
    print(f'    g_t={np.round(g[:k], 4).tolist()}')
    print(f'    s_t={np.round(s[:k], 4).tolist()}')
    print(
        f'    means(m_t={metrics.get("m_mean", 0.0):.4f}, '
        f'm_sem={metrics.get("m_sem_mean", 0.0):.4f}, '
        f'm_sur={metrics.get("m_sur_mean", 0.0):.4f}, '
        f'm_content={metrics.get("m_content_mean", 0.0):.4f}, '
        f'f={metrics.get("f_mean", 0.0):.4f}, '
        f'f_binge={metrics.get("f_binge_mean", 0.0):.4f}, '
        f'f_repeat={metrics.get("f_repeat_mean", 0.0):.4f}, '
        f'g_t={metrics.get("g_mean", 0.0):.4f}, '
        f's_t={metrics.get("s_mean", 0.0):.4f})'
    )
    print(
        f'    abs(|m|={metrics.get("m_abs_mean", 0.0):.4f}, '
        f'|m_sem|={metrics.get("m_sem_abs_mean", 0.0):.4f}, '
        f'|m_sur|={metrics.get("m_sur_abs_mean", 0.0):.4f}, '
        f'|m_content|={metrics.get("m_content_abs_mean", 0.0):.4f}, '
        f'|fat_res|={metrics.get("fatigue_res_abs_mean", 0.0):.4f}, '
        f'|p|={metrics.get("p_abs_mean", 0.0):.4f}, '
        f'|d|={metrics.get("d_abs_mean", 0.0):.4f}, '
        f'|e|={metrics.get("e_abs_mean", 0.0):.4f})'
    )


def train(cfg: Config):
    set_seed(cfg.seed)
    ensure_dir(cfg.save_path)
    csv_path = os.path.join(cfg.save_path, 'train_log.csv')
    if os.path.exists(csv_path):
        os.remove(csv_path)

    reader = build_reader(cfg)
    lineid_map, feat_memmap = load_mapping_and_memmap(cfg)
    train_loader = build_dataloader(cfg, 'train', reader, lineid_map, feat_memmap)
    dev_loader = build_dataloader(cfg, 'dev', reader, lineid_map, feat_memmap)

    model, criterion = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler_kwargs = dict(
        optimizer=optimizer,
        mode='max',
        factor=cfg.lr_factor,
        patience=cfg.lr_patience,
        min_lr=cfg.min_lr,
    )
    try:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            verbose=True,
            **scheduler_kwargs,
        )
    except TypeError:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(**scheduler_kwargs)

    best_score = -1e18
    best_epoch = 0
    patience = 0
    base_gamma_fatigue = cfg.gamma_fatigue

    for epoch in range(1, cfg.epochs + 1):
        update_warmup_lr(optimizer, cfg.lr, epoch, cfg.warmup_epochs)
        fatigue_scale = compute_fatigue_warmup_scale(epoch, cfg.fatigue_warmup_epochs)
        applied_fatigue_scale = cfg.fatigue_max_scale * fatigue_scale
        model.stop_mechanism.fatigue_scale = applied_fatigue_scale
        criterion.gamma_fatigue = base_gamma_fatigue * applied_fatigue_scale

        train_metrics = train_one_epoch(model, criterion, train_loader, optimizer, cfg)
        dev_metrics = evaluate(model, criterion, dev_loader, cfg.device, cfg)

        monitor_value = dev_metrics[cfg.monitor]
        scheduler.step(monitor_value)
        lr_now = optimizer.param_groups[0]['lr']

        improved = is_better(monitor_value, best_score, cfg.min_delta)
        if improved:
            best_score = monitor_value
            best_epoch = epoch
            patience = 0
            save_checkpoint(os.path.join(cfg.save_path, 'best_model.pt'), model, optimizer, epoch, best_score, best_epoch)
        else:
            patience += 1

        save_checkpoint(os.path.join(cfg.save_path, 'last_model.pt'), model, optimizer, epoch, best_score, best_epoch)

        row = {
            'epoch': epoch,
            'lr': lr_now,
            'train_loss': train_metrics['loss'],
            'dev_loss': dev_metrics['loss'],
            'train_mae': train_metrics['MAE'],
            'dev_mae': dev_metrics['MAE'],
            'train_hit1': train_metrics['Hit@1_leave'],
            'dev_hit1': dev_metrics['Hit@1_leave'],
            'train_hit2': train_metrics['Hit@2_leave'],
            'dev_hit2': dev_metrics['Hit@2_leave'],
            'train_exact_mae': train_metrics['ExactStopMAE'],
            'dev_exact_mae': dev_metrics['ExactStopMAE'],
            'train_exact_hit1': train_metrics['ExactStopHit@1'],
            'dev_exact_hit1': dev_metrics['ExactStopHit@1'],
            'train_hr1': train_metrics['HR@1'],
            'dev_hr1': dev_metrics['HR@1'],
            'train_hr5': train_metrics['HR@5'],
            'dev_hr5': dev_metrics['HR@5'],
            'train_hr10': train_metrics['HR@10'],
            'dev_hr10': dev_metrics['HR@10'],
            'train_ndcg5': train_metrics['NDCG@5'],
            'dev_ndcg5': dev_metrics['NDCG@5'],
            'train_ndcg10': train_metrics['NDCG@10'],
            'dev_ndcg10': dev_metrics['NDCG@10'],
            'best_epoch': best_epoch,
            'best_score': best_score,
            'patience': patience,
            'fatigue_scale': applied_fatigue_scale,
            'train_true_mean': train_metrics['true_stop_mean'],
            'train_pred_mean': train_metrics['pred_stop_mean'],
            'dev_true_mean': dev_metrics['true_stop_mean'],
            'dev_pred_mean': dev_metrics['pred_stop_mean'],
            'train_argmax_mean': train_metrics['argmax_stop_mean'],
            'dev_argmax_mean': dev_metrics['argmax_stop_mean'],
            'train_true_unique': train_metrics['true_stop_unique'],
            'train_pred_unique': train_metrics['pred_stop_unique'],
            'dev_true_unique': dev_metrics['true_stop_unique'],
            'dev_pred_unique': dev_metrics['pred_stop_unique'],
            'train_argmax_unique': train_metrics['argmax_stop_unique'],
            'dev_argmax_unique': dev_metrics['argmax_stop_unique'],
            'train_loss_survival': train_metrics['loss_survival'],
            'dev_loss_survival': dev_metrics['loss_survival'],
            'train_loss_type': train_metrics['loss_type'],
            'dev_loss_type': dev_metrics['loss_type'],
            'train_loss_pair': train_metrics['loss_pair'],
            'dev_loss_pair': dev_metrics['loss_pair'],
            'train_loss_mismatch': train_metrics['loss_mismatch'],
            'dev_loss_mismatch': dev_metrics['loss_mismatch'],
            'train_loss_fatigue': train_metrics['loss_fatigue'],
            'dev_loss_fatigue': dev_metrics['loss_fatigue'],
            'train_loss_exact_stop': train_metrics['loss_exact_stop'],
            'dev_loss_exact_stop': dev_metrics['loss_exact_stop'],
            'train_jaccard': train_metrics['JaccardSim'],
            'dev_jaccard': dev_metrics['JaccardSim'],
            'train_prob_auc': train_metrics['ProbAUC'],
            'dev_prob_auc': dev_metrics['ProbAUC'],
            'train_leave_ctr': train_metrics['LeaveCTR'],
            'dev_leave_ctr': dev_metrics['LeaveCTR'],
            'train_leave_ctr_view': train_metrics['LeaveCTR_view'],
            'dev_leave_ctr_view': dev_metrics['LeaveCTR_view'],
        }
        append_csv(csv_path, round_row_values(row, cfg.csv_float_digits), write_header=(epoch == 1))

        print(
            f'[Epoch {epoch:02d}] '
            f'train_loss={train_metrics["loss"]:.4f} dev_loss={dev_metrics["loss"]:.4f} | '
            f'train_mae={train_metrics["MAE"]:.3f} dev_mae={dev_metrics["MAE"]:.3f} | '
            f'train_hit1={train_metrics["Hit@1_leave"]:.3f} dev_hit1={dev_metrics["Hit@1_leave"]:.3f} | '
            f'train_hit2={train_metrics["Hit@2_leave"]:.3f} dev_hit2={dev_metrics["Hit@2_leave"]:.3f} | '
            f'train_exact={train_metrics["ExactStopHit@1"]:.3f} dev_exact={dev_metrics["ExactStopHit@1"]:.3f} | '
            f'train_hr1={train_metrics["HR@1"]:.3f} dev_hr1={dev_metrics["HR@1"]:.3f} | '
            f'train_hr5={train_metrics["HR@5"]:.3f} dev_hr5={dev_metrics["HR@5"]:.3f} | '
            f'train_hr10={train_metrics["HR@10"]:.3f} dev_hr10={dev_metrics["HR@10"]:.3f} | '
            f'train_ndcg5={train_metrics["NDCG@5"]:.3f} dev_ndcg5={dev_metrics["NDCG@5"]:.3f} | '
            f'train_ndcg10={train_metrics["NDCG@10"]:.3f} dev_ndcg10={dev_metrics["NDCG@10"]:.3f} | '
            f'lr={lr_now:.2e} | fat_scale={applied_fatigue_scale:.2f} | best={"YES" if improved else "NO"} | patience={patience}/{cfg.early_stop_patience}'
        )
        print(
            f'  train stop: true(mean={train_metrics["true_stop_mean"]:.2f},u={train_metrics["true_stop_unique"]}) '
            f'pred(mean={train_metrics["pred_stop_mean"]:.2f},u={train_metrics["pred_stop_unique"]}) '
            f'argmax(mean={train_metrics["argmax_stop_mean"]:.2f},u={train_metrics["argmax_stop_unique"]})'
        )
        print(
            f'  dev   stop: true(mean={dev_metrics["true_stop_mean"]:.2f},u={dev_metrics["true_stop_unique"]}) '
            f'pred(mean={dev_metrics["pred_stop_mean"]:.2f},u={dev_metrics["pred_stop_unique"]}) '
            f'argmax(mean={dev_metrics["argmax_stop_mean"]:.2f},u={dev_metrics["argmax_stop_unique"]})'
        )
        print(
            f'  loss parts: train(surv={train_metrics["loss_survival"]:.4f}, type={train_metrics["loss_type"]:.4f}, '
            f'pair={train_metrics["loss_pair"]:.4f}, mismatch={train_metrics["loss_mismatch"]:.4f}, fatigue={train_metrics["loss_fatigue"]:.4f}, exact={train_metrics["loss_exact_stop"]:.4f}) '
            f'dev(surv={dev_metrics["loss_survival"]:.4f}, type={dev_metrics["loss_type"]:.4f}, '
            f'pair={dev_metrics["loss_pair"]:.4f}, mismatch={dev_metrics["loss_mismatch"]:.4f}, fatigue={dev_metrics["loss_fatigue"]:.4f}, exact={dev_metrics["loss_exact_stop"]:.4f})'
        )
        print(
            f'  aux metrics: '
            f'train(ProbAUC={train_metrics["ProbAUC"]:.4f}, LeaveMSE={train_metrics["LeaveMSE"]:.4f}, '
            f'Jaccard={train_metrics["JaccardSim"]:.4f}, LeaveCTR={train_metrics["LeaveCTR"]:.4f}) | '
            f'dev(ProbAUC={dev_metrics["ProbAUC"]:.4f}, LeaveMSE={dev_metrics["LeaveMSE"]:.4f}, '
            f'Jaccard={dev_metrics["JaccardSim"]:.4f}, LeaveCTR={dev_metrics["LeaveCTR"]:.4f})'
        )
        print_bias_debug('train', train_metrics, cfg.debug_first_k_segments)
        print_bias_debug('dev', dev_metrics, cfg.debug_first_k_segments)

        if patience >= cfg.early_stop_patience:
            print(f'Early stopping triggered at epoch {epoch}. Best dev_{cfg.monitor}={best_score:.4f} @ epoch {best_epoch}.')
            break

    print('Training finished.')
    print(f'Best monitor {cfg.monitor} = {best_score:.4f} @ epoch {best_epoch}')


if __name__ == '__main__':
    cfg = Config()
    train(cfg)
