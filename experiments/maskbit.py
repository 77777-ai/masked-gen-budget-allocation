"""R6 MaskBit-12 short-run calibration and confirmation (R5 confidence ordering).

Uses MaskBit-12's exact official LFQBert generator, ConvVQModel 12-bit tokenizer,
arccos masking schedule, confidence + Gumbel(randomize_temperature=8.2) unmasking,
and a common amplitude/exponent grid for all four policies.
Strictly enforces total_nfe == 16 per image via runtime assertions.
"""
import os, sys, json, math, time, argparse
import numpy as np
import torch

ROOT = '/home/vsd/maskbit'
sys.path.insert(0, ROOT + '/code')
sys.path.insert(0, '/home/vsd')
from omegaconf import OmegaConf
from modeling.conv_vqgan import ConvVQModel
from modeling.bert import LFQBert
from modeling.modules.masking import get_masking_ratio
from modeling.modules.factorization import combine_factorized_tokens
from fidcore import fid_from_feats, clean_resize_batch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3


def knn_radii(X, k, dev, chunk=2048):
    X = X.to(dev).float(); n = len(X); out = torch.empty(n, device=dev); sq = (X * X).sum(1)
    for s in range(0, n, chunk):
        d = sq[s:s + chunk, None] + sq[None] - 2 * X[s:s + chunk] @ X.T
        out[s:s + chunk] = d.clamp_min(0).sqrt().kthvalue(k + 1, dim=1).values
    return out


def cross_dist(A, B, dev, chunk=2048):
    A = A.to(dev).float(); B = B.to(dev).float(); sa = (A * A).sum(1); sb = (B * B).sum(1)
    out = torch.empty(len(A), len(B), device=dev)
    for s in range(0, len(A), chunk):
        d = sa[s:s + chunk, None] + sb[None] - 2 * A[s:s + chunk] @ B.T
        out[s:s + chunk] = d.clamp_min(0).sqrt()
    return out


@torch.no_grad()
def compute_prdc(real, fake, k, dev):
    rr = knn_radii(real, k, dev); fr = knn_radii(fake, k, dev); D = cross_dist(fake, real, dev)
    return dict(
        precision=float((D <= rr[None]).any(1).float().mean().item()),
        recall=float((D.T <= fr[None]).any(1).float().mean().item()),
        density=float(((D <= rr[None]).sum(1).float() / k).mean().item()),
        coverage=float((D.min(0).values <= rr).float().mean().item()),
    )


def sample_with_topp(probs, top_p):
    """Sample from categorical probs [B, 256, 2, 64] with optional nucleus top-p."""
    if top_p < 1.0:
        sp, si = torch.sort(probs, dim=-1, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        keep = (cs - sp) < top_p
        keep[..., 0] = True
        sp = sp * keep
        sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        idx_sorted = torch.distributions.Categorical(sp).sample()
        tok = si.gather(-1, idx_sorted.unsqueeze(-1)).squeeze(-1)
        return tok
    return torch.distributions.Categorical(probs).sample()


CONFIGS = {
    'std':   dict(T=8, start_t=0, stride=1, top_p=1.00),
    'late':  dict(T=11,start_t=6, stride=1, top_p=0.95),
    'old':   dict(T=13,start_t=7, stride=2, top_p=0.95),
    'fixed': dict(T=13,start_t=7, stride=2, top_p=0.95),
}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True, choices=list(CONFIGS.keys()))
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--bs', type=int, default=50)
    ap.add_argument('--split_id', type=int, required=True)
    ap.add_argument('--w',type=float,required=True)
    ap.add_argument('--power',type=float,required=True)
    ap.add_argument('--incep', default='/home/vsd/Halton-MaskGIT/saved_networks/weights-inception-2015-12-05-6726825d.pth')
    ap.add_argument('--stats', default='/home/vsd/Halton-MaskGIT/saved_networks/ImageNet_256_train_stats.pt')
    ap.add_argument('--real', default='/home/vsd/results/real_feats.pt')
    a = ap.parse_args()

    cfg_p = CONFIGS[a.policy]
    os.makedirs(a.out, exist_ok=True)
    out_json = os.path.join(a.out, f'{a.policy}_w{a.w:g}_p{a.power:g}_s{a.split_id}_n{a.n}.json')
    if os.path.exists(out_json):
        print(f'[SKIP] Already exists: {out_json}', flush=True)
        return

    dev = torch.device('cuda')
    T0 = time.time()
    torch.manual_seed(20261223 + a.split_id * 1000)

    def log(*x):
        print(f'[MB12/{a.policy}/s{a.split_id} {(time.time()-T0)/60:5.2f}m]', *x, flush=True)

    cfg = OmegaConf.load(ROOT + '/code/configs/generator/maskbit_generator_12bit.yaml')
    tok_path = ROOT + '/tokenizer_12bit/maskbit_tokenizer_12bit.bin'
    gen_path = ROOT + '/generator_12bit/maskbit_generator_12bit.bin'

    tokenizer = ConvVQModel(cfg.model.vq_model, legacy=False)
    tokenizer.load_pretrained(tok_path)
    tokenizer.eval().requires_grad_(False).to(dev)

    m = cfg.model.mlm_model
    gen = LFQBert(
        img_size=256, hidden_dim=m.hidden_dim, codebook_size=cfg.model.vq_model.codebook_size,
        codebook_splits=m.codebook_splits, depth=m.depth, heads=m.heads, mlp_dim=m.mlp_dim,
        dropout=m.dropout, use_prenorm=m.use_prenorm,
        input_stride=2 ** (cfg.model.vq_model.num_resolutions - 1),
    )
    gen.load_pretrained(gen_path, rename_keys={'token_emb': 'input_proj'})
    gen.eval().requires_grad_(False).to(dev)

    incep = FeatureExtractorInceptionV3(
        'inception-v3-compat', ['2048', 'logits_unbiased'], feature_extractor_weights_path=a.incep
    ).to(dev).eval()

    mask_token = 64
    spatial_size = 256
    num_splits = 2
    num_maskable = spatial_size * num_splits
    r_temp = float(m.randomize_temperature)  # 8.2
    s_temp = float(m.softmax_temperature)    # 1.0
    T = cfg_p['T']; st = cfg_p['start_t']; stride = cfg_p['stride']
    w_base = a.w; spow = a.power; top_p = cfg_p['top_p']

    NFE = {'cond': 0, 'uncond': 0}

    def fwd(tokens, labels, drop):
        B = tokens.shape[0]
        NFE['uncond' if drop else 'cond'] += B
        return gen(tokens.clone(), labels, torch.full((B,), bool(drop), dtype=torch.bool, device=dev))

    gumbel = torch.distributions.Gumbel(loc=0.0, scale=1.0)
    labels_all = torch.arange(a.n) % 1000
    all_feats, all_logits = [], []

    for idx0 in range(0, a.n, a.bs):
        labels = labels_all[idx0:idx0 + a.bs].to(dev)
        B = len(labels)
        n0 = dict(NFE)

        masked_tokens = torch.full((B, spatial_size, num_splits), mask_token, device=dev, dtype=torch.long)
        mask = (masked_tokens == mask_token)
        u_cache = None

        for i in range(T):
            progress = (i + 1) / float(T)
            c_logits = fwd(masked_tokens, labels, False)
            if i < st:
                logits = c_logits
                cur_top_p = top_p
            else:
                if (i - st) % stride == 0:
                    u_cache = fwd(masked_tokens, labels, True)
                    if a.policy=='fixed':
                        residual = c_logits-u_cache
                scale = w_base * (1.0 - math.cos(((i / float(T)) ** spow) * math.pi)) * 0.5
                logits = c_logits + scale * (residual if a.policy=='fixed' else c_logits-u_cache)
                cur_top_p = 1.0

            probs = torch.softmax(logits / s_temp, dim=-1)
            predicted_tokens = sample_with_topp(probs, cur_top_p)
            num_masked = torch.sum(mask, dim=(1, 2))[0]
            predicted_tokens = torch.where(mask, predicted_tokens, masked_tokens)

            confidence = torch.gather(probs, -1, predicted_tokens.unsqueeze(-1)).squeeze(-1)
            confidence = torch.where(mask, confidence, torch.inf)
            noise = gumbel.sample(predicted_tokens.size()).to(dev) * r_temp * (1.0 - progress)
            confidence = torch.log(confidence.clamp_min(1e-12)) + noise

            mask_ratio = get_masking_ratio(progress, mode='arccos').to(dev)
            mask_len = torch.floor(mask_ratio * num_maskable)
            num_tokens_to_mask = torch.clamp(mask_len, torch.ones_like(num_masked), num_masked - 1).long()
            sorted_confidence = torch.sort(confidence.view(B, -1), dim=-1).values
            threshold = sorted_confidence[:, num_tokens_to_mask - 1]
            should_mask = (confidence <= threshold.unsqueeze(-1).unsqueeze(-1))
            masked_tokens = torch.where(should_mask, mask_token, predicted_tokens)
            mask = (masked_tokens == mask_token)

        tot_nfe = (NFE['cond'] - n0['cond']) + (NFE['uncond'] - n0['uncond'])
        assert tot_nfe == 16 * B, f'NFE mismatch: {tot_nfe} != {16*B}'
        assert NFE['cond']-n0['cond']==T*B
        assert NFE['uncond']-n0['uncond']==(16-T)*B

        comb = combine_factorized_tokens(predicted_tokens, cfg.model.vq_model.codebook_size, num_splits)
        img = tokenizer.decode_tokens(comb)
        img = torch.clamp(img, 0.0, 1.0) * 2.0 - 1.0
        x = clean_resize_batch(img).to(dev)
        f, l = incep(x)
        all_feats.append(f.float().cpu()); all_logits.append(l.float().cpu())

        if (idx0 // a.bs) % 20 == 0 or idx0 + B == a.n:
            log(f'{idx0 + B}/{a.n}')

    feats = torch.cat(all_feats); logits = torch.cat(all_logits)
    metrics = fid_from_feats(feats.double(), logits, a.stats)
    real_feats = torch.load(a.real, weights_only=False)['feats'][:10000]
    metrics.update(compute_prdc(real_feats, feats, 3, dev))
    metrics.update(
        model='MaskBit-12-native', policy=a.policy, budget=16, n=a.n, split_id=a.split_id,
        w=a.w, power=a.power, bs=a.bs, top_p=top_p,
        cond_nfe=NFE['cond'] // a.n, uncond_nfe=NFE['uncond'] // a.n,
        total_nfe=(NFE['cond'] + NFE['uncond']) // a.n,
        seconds=round(time.time() - T0, 1),
        peak_mem_GB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
    )
    if a.n==10000:
        np.savez_compressed(out_json[:-5]+'.npz',feat=feats.numpy(),label=labels_all.numpy())
    with open(out_json, 'x') as file:
        file.write(json.dumps(metrics, indent=2,allow_nan=False))
    log('RESULT:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}))


if __name__ == '__main__':
    main()
