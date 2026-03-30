"""
消融实验：FaCCS v2 并行双路设计
运行：cd e:/FaCCS && python MMinterest/utils/run_ablation.py
"""
import sys, os, json, math
import torch

# 路径设置
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'MMinterest', 'utils'))
sys.path.insert(0, os.path.join(ROOT, 'MMinterest'))
sys.path.insert(0, os.path.join(ROOT))

from train_main import (
    Config, build_reader, build_dataloader, load_mapping_and_memmap,
    build_model, move_to_device, forward_model,
    init_eval_meter, update_eval_meter, finalize_eval_meter,
)

try:
    from MMinterest.models.stop_mechanism import decode_stop_probability
except ImportError:
    from models.stop_mechanism import decode_stop_probability

CKPT = os.path.join(ROOT, 'checkpoints_faccs_v2', 'best_model.pt')
VARIANTS = ['full', 'no_fatigue', 'no_mismatch', 'no_bias']


def apply_variant(outputs, batch, variant):
    """对 outputs 做消融干预，返回修改后的 outputs（就地修改）"""
    if variant == 'full':
        return outputs

    photo_mask = batch['photo_mask'].bool()

    if variant == 'no_fatigue':
        # f 置零 -> lambda_logit 减去 f 贡献
        f = outputs['f']                                # [B, 1]
        outputs['f'] = torch.zeros_like(f)
        outputs['lambda_logit'] = outputs['lambda_logit'] - f.unsqueeze(1)
        outputs['lambda_t'] = torch.sigmoid(outputs['lambda_logit']) * photo_mask.unsqueeze(-1).float()
        outputs['p_stop'] = decode_stop_probability(outputs['lambda_t'], photo_mask)

    elif variant == 'no_mismatch':
        # m_t 置零 -> lambda_logit 减去 m_t 贡献
        m_t = outputs['m_t']                            # [B, T, 1]
        outputs['m_t'] = torch.zeros_like(m_t)
        outputs['lambda_logit'] = outputs['lambda_logit'] - m_t
        outputs['lambda_t'] = torch.sigmoid(outputs['lambda_logit']) * photo_mask.unsqueeze(-1).float()
        outputs['p_stop'] = decode_stop_probability(outputs['lambda_t'], photo_mask)

    elif variant == 'no_bias':
        # p_t + d_t + e_t 置零 -> lambda_logit 减去 bias 贡献
        bias_sum = outputs['p_t'] + outputs['d_t'] + outputs['e_t']
        outputs['lambda_logit'] = outputs['lambda_logit'] - bias_sum
        outputs['lambda_t'] = torch.sigmoid(outputs['lambda_logit']) * photo_mask.unsqueeze(-1).float()
        outputs['p_stop'] = decode_stop_probability(outputs['lambda_t'], photo_mask)

    return outputs


def eval_variant(model, loader, device, variant, cfg):
    model.eval()
    meter = init_eval_meter()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            batch = move_to_device(batch, device)
            outputs = forward_model(model, batch)
            outputs = apply_variant(outputs, batch, variant)
            update_eval_meter(meter, outputs, batch,
                              threshold=cfg.threshold,
                              topk_permutation=cfg.topk_permutation)
            if cfg.max_eval_batches > 0 and batch_idx >= cfg.max_eval_batches:
                break

    return finalize_eval_meter(meter)


def main():
    cfg = Config()
    cfg.max_eval_batches = 0   # 全量评估

    reader = build_reader(cfg)
    lineid_map, feat_memmap = load_mapping_and_memmap(cfg)
    test_loader = build_dataloader(cfg, 'test', reader, lineid_map, feat_memmap)

    model, _ = build_model(cfg)
    ckpt = torch.load(CKPT, map_location=cfg.device)
    model.load_state_dict(ckpt['model'])
    model.to(cfg.device)

    baseline = {
        'HR@1': 0.4072, 'HR@5': 0.8214, 'NDCG@5': 0.6228,
        'HR@10': 0.9225, 'NDCG@10': 0.6572,
    }

    results = {}
    print(f"\n{'Variant':<15} {'HR@1':>7} {'HR@5':>7} {'NDCG@5':>8} {'HR@10':>7} {'NDCG@10':>9}")
    print(f"{'Baseline':<15} {baseline['HR@1']:>7.4f} {baseline['HR@5']:>7.4f} {baseline['NDCG@5']:>8.4f} {baseline['HR@10']:>7.4f} {baseline['NDCG@10']:>9.4f}")
    print('-' * 60)

    for variant in VARIANTS:
        print(f'Running: {variant}...', flush=True)
        metrics = eval_variant(model, test_loader, cfg.device, variant, cfg)
        results[variant] = {k: metrics[k] for k in ['HR@1', 'HR@5', 'NDCG@5', 'HR@10', 'NDCG@10']}
        r = results[variant]
        print(f"{variant:<15} {r['HR@1']:>7.4f} {r['HR@5']:>7.4f} {r['NDCG@5']:>8.4f} {r['HR@10']:>7.4f} {r['NDCG@10']:>9.4f}")

    out_path = os.path.join(ROOT, 'checkpoints_faccs_v2', 'ablation_results.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as fp:
        json.dump({'baseline': baseline, 'results': results}, fp, indent=2)
    print(f'\n消融结果已保存到 {out_path}')


if __name__ == '__main__':
    main()
