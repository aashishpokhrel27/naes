"""Leak-free hybrid correction for retrieval (MQRR), generalized to BOTH backbones (OpenAI QuickGELU, LAION-2B).

The headline retrieval numbers (31.8/54.9 OpenAI, 39.5/64.4 LAION-2B) use NO hybrid correction at all -- just
decomposition + two-template rank fusion. laion2b_retrieval_mqrr_cv.py tested the correction on LAION-2B only; this
is the same leak-free protocol (5-fold by image for COCO, by query for MSR-VTT; lambda grid includes 0; both the
amplified and one-sided correction forms), generalized to also run on the OpenAI backbone.

  python retrieval_mqrr_cv_backbone.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch --backbone openai
Output: outputs/retrieval_mqrr_cv/{backbone}_{tag}/{summary.csv,full_set_curve.csv}
"""
import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
from mcq_held_out_minimal import _wrap, encode_texts
from presence_calibration_factorial import NEAT

OPENAI_C = 0.22004440789527946

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402
sys.path.insert(0, str(b.ROOT / 'retrieval'))
from msrvtt_clip_baseline import extract_frames, resolve_video  # noqa: E402

K = 50
FOLDS = 5
LAMBDAS = {'amplified': [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0],
           'one_sided': [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]}


def dense(x):
    order = x.argsort(dim=1, descending=True)
    r = torch.empty_like(x)
    r.scatter_(1, order, torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).expand_as(x))
    return r


def correct(a, e, lam, mu, sd, c, form):
    if form == 'amplified':
        return a + lam * (c - e) * torch.sigmoid((a - mu) / sd)
    return a - lam * torch.clamp(e - c, min=0)


def video_gallery(paths, model, prep, device, cache):
    import torch.nn.functional as F
    if cache.exists():
        return torch.load(cache, weights_only=True).float()
    feats = []
    with torch.inference_mode():
        for s in range(0, len(paths), 16):
            images, lengths = [], []
            for p in paths[s:s + 16]:
                frames, failed = extract_frames(p, 4)
                assert not failed and len(frames) == 4, p
                lengths.append(len(frames))
                images.extend(prep(f.convert('RGB')) for f in frames)
            z = model.encode_image(torch.stack(images).to(device)).float()
            feats.append(F.normalize(z.reshape(len(lengths), 4, z.shape[-1]).mean(1), dim=-1).cpu())
    g = torch.cat(feats)
    torch.save(g, cache)
    return g


def image_gallery(ids, model, prep, device, cache):
    import torch.nn.functional as F
    from PIL import Image
    if cache.exists():
        return torch.load(cache, weights_only=True).float()
    feats = []
    with torch.inference_mode():
        for s in range(0, len(ids), 64):
            x = torch.stack([prep(Image.open(NEAT / 'raw_data/images/val2017' / f'{i:012d}.jpg').convert('RGB'))
                             for i in ids[s:s + 64]]).to(device)
            feats.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu())
    g = torch.cat(feats)
    torch.save(g, cache)
    return g


def run_dataset(name, captions, targets, folds, gallery, model, tok, ns, nt, c, device, curves, summary):
    n = len(captions)
    with torch.inference_mode():
        parsed = parse_captions(captions, ns, nt, device=device)
    affirmed = [p['affirmed'] if p['route'] == 'hybrid' else cap for p, cap in zip(parsed, captions)]
    phrase = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
    feats = [encode_texts([_wrap(a, w) for a in affirmed], model, tok, device, batch_size=128).to(device) for w in ['{}', 'a photo of {}']]
    tgt = torch.tensor(targets, device=device)
    with torch.inference_mode():
        sim0, sim1 = feats[0] @ gallery.T, feats[1] @ gallery.T
        base_mr = (dense(sim0) + dense(sim1)) / 2
        base_rank = ((base_mr < base_mr.gather(1, tgt[:, None])).sum(1) + 1).cpu().numpy()
    R = np.array([i for i in range(n) if phrase[i]])
    print(f'{name}: {len(R)}/{n} resolved hybrid queries, base R@1={100 * (base_rank <= 1).mean():.2f}', flush=True)
    Rt = torch.tensor(R, device=device)

    unique = list(dict.fromkeys(phrase[i] for i in R))
    pidx = {p: k for k, p in enumerate(unique)}
    with torch.inference_mode():
        denied = encode_texts([f'a photo of a {p}' for p in unique], model, tok, device, batch_size=256).to(device)
        s0, s1 = sim0[Rt], sim1[Rt]
        idx = torch.topk((s0 + s1) / 2, K, dim=1).indices
        a0, a1 = s0.gather(1, idx), s1.gather(1, idx)
        e = torch.stack([(gallery[idx[k]] * denied[pidx[phrase[R[k]]]][None, :]).sum(-1) for k in range(len(R))])
    tR = tgt[Rt]

    def ranks_for(form, lam, mu, sd):
        with torch.inference_mode():
            n0 = s0.clone().scatter_(1, idx, correct(a0, e, lam, mu[0], sd[0], c, form))
            n1 = s1.clone().scatter_(1, idx, correct(a1, e, lam, mu[1], sd[1], c, form))
            mr = (dense(n0) + dense(n1)) / 2
            return ((mr < mr.gather(1, tR[:, None])).sum(1) + 1).cpu().numpy()

    def stats(mask):
        m = torch.tensor(mask, device=device)
        return ([a0[m].mean(), a1[m].mean()], [a0[m].std().clamp_min(1e-6), a1[m].std().clamp_min(1e-6)])

    def metrics(ranks_all):
        return {f'R{k}': 100 * (ranks_all <= k).mean() for k in (1, 5, 10)}

    fold_of_R = folds[R]
    for form, grid in LAMBDAS.items():
        mu, sd = stats(np.ones(len(R), bool))
        best = None
        for lam in grid:
            rk = base_rank.copy()
            rk[R] = ranks_for(form, lam, mu, sd)
            m = metrics(rk)
            curves.append(dict(dataset=name, form=form, lam=lam, **m))
            if best is None or m['R1'] > best[1]['R1']:
                best = (lam, m)
        cv = base_rank.copy()
        chosen = []
        for fold in range(FOLDS):
            train = fold_of_R != fold
            mu, sd = stats(train)
            by_lam = {lam: ranks_for(form, lam, mu, sd) for lam in grid}
            lam_best = max(grid, key=lambda lam: ((by_lam[lam][train] <= 1).mean(), -lam))
            chosen.append(lam_best)
            cv[R[~train]] = by_lam[lam_best][~train]
            print(f'{name} {form} fold{fold}: lambda={lam_best}', flush=True)
        mb, mcv = metrics(base_rank), metrics(cv)
        rec = dict(dataset=name, form=form, base_R1=mb['R1'], base_R5=mb['R5'],
                   insample_lambda=best[0], insample_R1=best[1]['R1'], insample_R5=best[1]['R5'],
                   cv_R1=mcv['R1'], cv_R5=mcv['R5'], cv_lambdas=str(chosen),
                   cv_fixed_R1=int(((cv <= 1) & (base_rank > 1)).sum()), cv_broken_R1=int(((cv > 1) & (base_rank <= 1)).sum()))
        summary.append(rec)
        print(rec, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--backbone', choices=['openai', 'laion', 'negclip', 'negclip_negfull'], required=True)
    ap.add_argument('--datasets', default='coco,msrvtt')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.backbone == 'openai':
        label = 'openai'
    elif args.backbone in ('negclip', 'negclip_negfull'):
        import os
        os.environ['NEGCLIP_CKPT'] = args.backbone
        import local_ckpt_backbone as lb
        label = lb.OUT_ROOT
    else:
        import laion2b_backbone as lb
        label = 'laion' if lb.OUT_ROOT == 'laion2b' else lb.OUT_ROOT
    out = b.ISSUE / f'outputs/retrieval_mqrr_cv/{label}_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out.parent / f'cache_{label}'
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.backbone == 'openai':
        from quickgelu_model import clip_model
        model, prep, tok = clip_model(device)
        c = OPENAI_C
    else:
        model, prep, tok = lb.clip_model(device)
        c = json.loads((b.ISSUE / f'outputs/{lb.OUT_ROOT}/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    print(f'boundary c = {c}', flush=True)
    ns, nt = load_negsplit(str(Path(args.checkpoint)), device=device)
    curves, summary = [], []
    rng = np.random.default_rng(0)

    if 'coco' in args.datasets:
        source = pd.read_csv(b.ROOT / 'retrieval/COCO.csv')
        rows = [dict(image_id=int(r.image_id), caption=cap) for r in source.itertuples() for cap in ast.literal_eval(r.captions)]
        ids = sorted(source.image_id.astype(int))
        lookup = {x: i for i, x in enumerate(ids)}
        targets = np.array([lookup[r['image_id']] for r in rows])
        image_fold = rng.permutation(len(ids)) % FOLDS
        gallery = image_gallery(ids, model, prep, device, cache_dir / 'coco_gallery.pt').to(device)
        run_dataset('COCO', [r['caption'] for r in rows], targets, image_fold[targets], gallery, model, tok, ns, nt, c, device, curves, summary)

    if 'msrvtt' in args.datasets:
        df = pd.read_csv(b.ROOT / 'retrieval/MSRvtt.csv')
        captions = [str(ast.literal_eval(x)[0]) for x in df.captions]
        root = NEAT / 'raw_data/videos/TestVideo'
        paths = [resolve_video(str(x), str(root)) for x in df.filepath]
        gallery = video_gallery(paths, model, prep, device, cache_dir / 'msrvtt_gallery.pt').to(device)
        folds = rng.permutation(len(captions)) % FOLDS
        run_dataset('MSR-VTT', captions, np.arange(len(captions)), folds, gallery, model, tok, ns, nt, c, device, curves, summary)

    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(curves).to_csv(out / 'full_set_curve.csv', index=False)
    print(pd.DataFrame(summary).round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
