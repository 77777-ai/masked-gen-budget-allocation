"""KBS R5 Item 2 & 3:
(A) Strict Fixed-T=13 No-Reuse Ablation (16 NFE = 13c + 3u: rounds 7,9,11 guided; rounds 8,10,12 UNGUIDED w=0, no cache reuse).
    Crossed with top_p=1.00 and top_p=0.95 -> completes the confounder-free 2x2 table at fixed T=13, 16 NFE!
(B) Unified PD-CG + DMS Paired Generator (16 NFE):
    Generates PAIRED per-image Inception features, logits, labels, and seed IDs for:
      - Arm A: NFE16_ours_T13 (PD-CG: 13c+3u, top_p=0.95, cache reuse, w=3.2)
      - Arm B: NFE16_lateG_T11 (Late-Window: 11c+5u, top_p=1.00, no cache, w=3.593)
    Saves compressed .npz per stream (dev split_id=90, eval split_id=91,92,93, 10,000 pairs each)
    for exact Paired Mixed-Moment Selection vs Deployment-Matched Selection (DMS)!
"""
import os, sys, json, math, time, argparse, types
import numpy as np
import torch

VSD = '/home/vsd'
sys.path.insert(0, VSD)
sys.path.insert(0, os.path.join(VSD, 'Halton-MaskGIT'))
try:
    import einops  # noqa
except ImportError:
    m = types.ModuleType('einops')
    m.rearrange = lambda *a, **k: None
    sys.modules['einops'] = m

from measure_tc import load_models, schedule, V, MASK, N, H, ORDERS_PATH
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from fidcore import clean_resize_batch, fid_from_feats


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


def draw_from_logits(logit_sel, u, top_p=1.0):
    o = []
    for i in range(0, logit_sel.shape[0], 25):
        lg = logit_sel[i:i + 25].double()
        probs = torch.softmax(lg, -1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, dim=-1, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            keep = (cs - sp) < top_p
            keep[..., 0] = True
            sp = sp * keep
            cdf = torch.cumsum(sp, dim=-1)
            idx_in_sorted = torch.searchsorted(cdf, (u[i:i + 25] * cdf[..., -1]).unsqueeze(-1)).squeeze(-1).clamp(max=V - 1)
            tok = si.gather(-1, idx_in_sorted.unsqueeze(-1)).squeeze(-1)
            o.append(tok)
        else:
            cdf = torch.cumsum(probs, -1)
            o.append(torch.searchsorted(cdf, (u[i:i + 25] * cdf[..., -1]).unsqueeze(-1)).squeeze(-1).clamp(max=V - 1))
    return torch.cat(o)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['noreuse_notopp', 'noreuse_topp', 'residual_notopp', 'residual_topp', 'dms_pairs'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--bs', type=int, default=125)
    ap.add_argument('--split_id', type=int, required=True)
    ap.add_argument('--incep', default=VSD + '/Halton-MaskGIT/saved_networks/weights-inception-2015-12-05-6726825d.pth')
    ap.add_argument('--stats', default=VSD + '/Halton-MaskGIT/saved_networks/ImageNet_256_train_stats.pt')
    ap.add_argument('--real', default=VSD + '/results/real_feats.pt')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    out_tag = f'{a.mode}_n{a.n}_s{a.split_id}'
    out_json = os.path.join(a.out, f'{out_tag}.json')
    out_npz = os.path.join(a.out, f'{out_tag}.npz')
    if os.path.exists(out_json) and (a.mode != 'dms_pairs' or os.path.exists(out_npz)):
        print(f'[SKIP] Already exists: {out_json}', flush=True)
        return

    dev = torch.device('cuda')
    T0 = time.time()
    SEED = 20261223
    W_SRC = 2.4 * 256.0 / 171.0

    def log(*x):
        print(f'[{a.mode}/s{a.split_id} {(time.time()-T0)/60:5.2f}m]', *x, flush=True)

    vit, vq = load_models(
        VSD + '/Halton-MaskGIT/saved_networks/ImageNet_256_base.pth',
        VSD + '/Halton-MaskGIT/saved_networks/vq_ds16_c2i.pt',
        'base', dev
    )
    BO = torch.tensor(json.load(open(ORDERS_PATH))['vac'], dtype=torch.long)
    incep = FeatureExtractorInceptionV3(
        'inception-v3-compat', ['2048', 'logits_unbiased'], feature_extractor_weights_path=a.incep
    ).to(dev).eval()

    NFE = {'cond': 0, 'uncond': 0}

    def fwd(code, labels, drop):
        B = code.shape[0]
        NFE['uncond' if drop else 'cond'] += B
        return vit(
            code.view(-1, H, H), labels, torch.full((B,), bool(drop), dtype=torch.bool, device=dev)
        ).float()[..., :V]

    def setup(idx):
        orders, U = [], []
        for i in idx:
            r = np.random.default_rng(np.random.SeedSequence([SEED, 51, a.split_id, int(i)]))
            dy, dx = int(r.integers(0, H)), int(r.integers(0, H))
            by, bx = BO // H, BO % H
            orders.append(((by + dy) % H) * H + (bx + dx) % H)
            U.append(torch.from_numpy(r.random(N)))
        return torch.stack(orders).to(dev), torch.stack(U).to(dev).clamp(1e-12, 1 - 1e-12)

    def featurize(code):
        fs, ls = [], []
        for cs in range(0, len(code), 25):
            img = clean_resize_batch(vq.decode_code(code[cs:cs + 25].view(-1, H, H)).clamp(-1, 1)).to(dev)
            f, l = incep(img)
            fs.append(f.float().cpu()); ls.append(l.float().cpu())
        return torch.cat(fs), torch.cat(ls)

    def run_arm(labels, order, U, T, st, stride, reuse, w, top_p):
        ks = list(schedule(T, 'arccos'))
        code = torch.full((len(labels), N), MASK, dtype=torch.long, device=dev)
        ptr = 0; u_cache = None; delta_cache = None
        for t, k in enumerate(ks):
            c = fwd(code, labels, False)
            S = order[:, ptr:ptr + k]
            c_sel = c.gather(1, S.unsqueeze(-1).expand(-1, -1, V))
            if t < st:
                tok = draw_from_logits(c_sel, U.gather(1, S), top_p=top_p)
            else:
                if (t - st) % stride == 0:
                    u_cache = fwd(code, labels, True)
                    if reuse == 'residual':
                        delta_cache = c - u_cache
                    u_sel = u_cache.gather(1, S.unsqueeze(-1).expand(-1, -1, V))
                    tok = draw_from_logits(c_sel + w * (c_sel - u_sel), U.gather(1, S), top_p=1.0)
                elif reuse == 'residual':
                    d_sel = delta_cache.gather(1, S.unsqueeze(-1).expand(-1, -1, V))
                    tok = draw_from_logits(c_sel + w * d_sel, U.gather(1, S), top_p=1.0)
                elif reuse:
                    u_sel = u_cache.gather(1, S.unsqueeze(-1).expand(-1, -1, V))
                    tok = draw_from_logits(c_sel + w * (c_sel - u_sel), U.gather(1, S), top_p=1.0)
                else:
                    # No reuse: unguided conditional step
                    tok = draw_from_logits(c_sel, U.gather(1, S), top_p=1.0)
            code.scatter_(1, S, tok)
            ptr += k
        assert ptr == N and int((code == MASK).sum()) == 0
        return code

    labels_all = torch.arange(a.n) % 1000
    real_feats = torch.load(a.real, weights_only=False)['feats'][:10000]

    if a.mode in ('noreuse_notopp', 'noreuse_topp', 'residual_notopp', 'residual_topp'):
        tp = 0.95 if a.mode.endswith('_topp') else 1.00
        reuse_mode = 'residual' if a.mode.startswith('residual') else False
        all_f, all_l = [], []
        for i in range(0, a.n, a.bs):
            idx = list(range(i, min(a.n, i + a.bs)))
            B = len(idx); labels = labels_all[idx].to(dev); order, U = setup(idx); n0 = dict(NFE)
            code = run_arm(labels, order, U, T=13, st=7, stride=2, reuse=reuse_mode, w=3.2, top_p=tp)
            assert (NFE['cond'] - n0['cond']) + (NFE['uncond'] - n0['uncond']) == 16 * B
            f, l = featurize(code); all_f.append(f); all_l.append(l)
            if (i // a.bs) % 16 == 0 or i + B == a.n:
                log(f'{i + B}/{a.n}')
        feats = torch.cat(all_f); logits = torch.cat(all_l)
        m = fid_from_feats(feats.double(), logits, a.stats)
        m.update(compute_prdc(real_feats, feats, 3, dev))
        m.update(policy=f'NFE16_T13_{a.mode}', n=a.n, split_id=a.split_id,
                 cond_nfe=13, uncond_nfe=3, total_nfe=16, seconds=round(time.time() - T0, 1))
        json.dump(m, open(out_json, 'w'), indent=2)
        log('RESULT:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))

    else:
        # Paired Arm A (PD-CG T=13, 13c+3u) and Arm B (LateG T=11, 11c+5u) on identical seeds!
        fA, lA, fB, lB = [], [], [], []
        for i in range(0, a.n, a.bs):
            idx = list(range(i, min(a.n, i + a.bs)))
            B = len(idx); labels = labels_all[idx].to(dev); order, U = setup(idx); n0 = dict(NFE)
            cA = run_arm(labels, order, U, T=13, st=7, stride=2, reuse=True,  w=3.2,   top_p=0.95)
            cB = run_arm(labels, order, U, T=11, st=6, stride=1, reuse=False, w=W_SRC, top_p=1.00)
            assert (NFE['cond'] - n0['cond']) + (NFE['uncond'] - n0['uncond']) == 32 * B
            fa, la = featurize(cA); fb, lb = featurize(cB)
            fA.append(fa); lA.append(la); fB.append(fb); lB.append(lb)
            if (i // a.bs) % 16 == 0 or i + B == a.n:
                log(f'{i + B}/{a.n}')
        fA = torch.cat(fA); lA = torch.cat(lA); fB = torch.cat(fB); lB = torch.cat(lB)
        np.savez_compressed(
            out_npz,
            feat_A=fA.numpy().astype(np.float32), logit_A=lA.numpy().astype(np.float32),
            feat_B=fB.numpy().astype(np.float32), logit_B=lB.numpy().astype(np.float32),
            labels=labels_all.numpy().astype(np.int32), index=np.arange(a.n, dtype=np.int32),
            split_id=np.int32(a.split_id),
        )
        mA = fid_from_feats(fA.double(), lA, a.stats) | compute_prdc(real_feats, fA, 3, dev)
        mB = fid_from_feats(fB.double(), lB, a.stats) | compute_prdc(real_feats, fB, 3, dev)
        res = dict(split_id=a.split_id, n=a.n, arm_A='PD-CG_13c3u', arm_B='LateG_11c5u',
                   metrics_A=mA, metrics_B=mB, seconds=round(time.time() - T0, 1))
        json.dump(res, open(out_json, 'w'), indent=2)
        log(f'DONE: FID_A={mA["fid"]:.3f} (R={mA["recall"]:.4f}), FID_B={mB["fid"]:.3f} (R={mB["recall"]:.4f})')


if __name__ == '__main__':
    main()
