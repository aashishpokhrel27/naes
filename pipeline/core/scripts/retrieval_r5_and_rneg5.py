"""R@1/R@5 (original captions) and R-Neg@1/R-Neg@5 (negated captions),
computed directly with matched galleries and queries.

retrieval/{COCO,MSRvtt}-original.csv hold the SAME images/videos with the PRE-negation-augmentation captions, row- and
caption-index-aligned with retrieval/{COCO,MSRvtt}.csv (verified: caption i in the negated file is caption i in the
original file with a negation clause spliced in). So:

  R@1/R@5   plain CLIP retrieval using the untouched original caption, same gallery, same query positions.
            No negation is present in these captions, so no NegSplit/decomposition/correction applies -- this is
            method-independent and serves purely as the no-regression check KTN's R@5 column is.
  R-Neg@1/5 our method (affirmed decomposition + two-template rank fusion) on the NEGATED caption, with and without
            the fixed lambda=0.3 hybrid correction, with unlabeled five-fold gate moments.

Both columns use the identical gallery and the identical row order, so they are a matched pair per query.

  python retrieval_r5_and_rneg5.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch --backbone laion
Output: outputs/retrieval_r5_rneg5/{backbone}_{tag}/summary.csv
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
from retrieval_mqrr_cv_backbone import FOLDS, correct, dense, image_gallery, video_gallery
from paper_protocol import CALIBRATION, LAMBDA, global_reference, file_sha256, runtime_metadata

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402
sys.path.insert(0, str(b.ROOT / 'retrieval'))
from msrvtt_clip_baseline import resolve_video  # noqa: E402

def ranks_for_captions(captions, targets, gallery, model, tok, device, bs=256):
    feats = encode_texts(captions, model, tok, device, batch_size=bs).to(device)
    tgt = torch.tensor(targets, device=device)
    with torch.inference_mode():
        sim = dense(feats @ gallery.T)
    return ((sim < sim.gather(1, tgt[:, None])).sum(1) + 1).cpu().numpy()


def metrics(ranks):
    return {f'R{k}': 100 * (ranks <= k).mean() for k in (1, 5, 10)}


def negated_leak_free(name, captions, targets, folds, gallery, model, tok, ns, nt, c, device,
                     audit_dir=None, parsed=None):
    """Affirmative two-view rank fusion, with fixed-weight signed correction.

    Answers only evaluate recalls. No answer labels select lambda or gate moments.
    """
    n = len(captions)
    if parsed is None:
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
    print(f'{name}: {len(R)}/{n} resolved hybrid (negated) queries', flush=True)
    if audit_dir:
        Path(audit_dir).mkdir(parents=True, exist_ok=True)
        (Path(audit_dir) / 'parses.json').write_text(json.dumps(parsed))
    if not len(R):
        if audit_dir:
            np.savez_compressed(Path(audit_dir) / 'negated_ranks.npz',
                                targets=targets, folds=folds, base=base_rank, corrected=base_rank)
        return metrics(base_rank), metrics(base_rank)
    Rt = torch.tensor(R, device=device)
    unique = list(dict.fromkeys(phrase[i] for i in R))
    pidx = {p: k for k, p in enumerate(unique)}
    with torch.inference_mode():
        denied = encode_texts([f'a photo of a {p}' for p in unique], model, tok, device, batch_size=256).to(device)
        s0, s1 = sim0[Rt], sim1[Rt]
        idx = torch.topk((s0 + s1) / 2, min(50, gallery.shape[0]), dim=1).indices
        a0, a1 = s0.gather(1, idx), s1.gather(1, idx)
        e = torch.stack([(gallery[idx[k]] * denied[pidx[phrase[R[k]]]][None, :]).sum(-1) for k in range(len(R))])
    tR = tgt[Rt]

    def ranks_for(lam, mu, sd):
        with torch.inference_mode():
            n0 = s0.clone().scatter_(1, idx, correct(a0, e, lam, mu[0], sd[0], c, 'amplified'))
            n1 = s1.clone().scatter_(1, idx, correct(a1, e, lam, mu[1], sd[1], c, 'amplified'))
            mr = (dense(n0) + dense(n1)) / 2
            return ((mr < mr.gather(1, tR[:, None])).sum(1) + 1).cpu().numpy()

    def stats(mask):
        m = torch.tensor(mask, device=device)
        return ([a0[m].mean(), a1[m].mean()], [a0[m].std().clamp_min(1e-6), a1[m].std().clamp_min(1e-6)])

    fold_of_R = folds[R]
    corrected = base_rank.copy()
    gate_records = []
    for fold in range(FOLDS):
        train = fold_of_R != fold
        if not train.any():
            raise ValueError(f'{name}: no eligible training queries for fold {fold}')
        mu, sd = stats(train)
        ranks = ranks_for(LAMBDA, mu, sd)
        corrected[R[~train]] = ranks[~train]
        gate_records.append(dict(fold=fold, lambda_fixed=LAMBDA, n_train=int(train.sum()),
                                 mu0=float(mu[0]), mu1=float(mu[1]),
                                 sd0=float(sd[0]), sd1=float(sd[1])))
    print(f'{name}: fixed lambda = {LAMBDA} (no answer-based selection)', flush=True)
    if audit_dir:
        pd.DataFrame(gate_records).to_csv(Path(audit_dir) / 'gate_moments.csv', index=False)
        np.savez_compressed(Path(audit_dir) / 'negated_ranks.npz',
                            targets=targets, folds=folds, base=base_rank, corrected=corrected)
    return metrics(base_rank), metrics(corrected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--backbone', choices=['openai', 'laion', 'negclip', 'negclip_negfull'], required=True)
    ap.add_argument('--datasets', default='coco,msrvtt')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir', type=Path, default=None,
                    help='explicit output directory for summary and per-query audit artifacts')
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION,
                    help='external reference JSON; defaults to manuscript OpenAI/LAION references')
    args = ap.parse_args()
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but unavailable')
    datasets = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if not datasets or set(datasets) - {'coco', 'msrvtt'}:
        raise ValueError('--datasets must contain coco and/or msrvtt')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.backbone == 'openai':
        label = 'openai'
    elif args.backbone in ('negclip', 'negclip_negfull'):
        import os
        os.environ['NEGCLIP_CKPT'] = args.backbone
        import local_ckpt_backbone as lb
        label = lb.OUT_ROOT
    else:
        import laion2b_backbone as lb
        if lb.TAG != 'laion2b_s34b_b79k':
            raise ValueError('The manuscript protocol requires LAION_TAG=laion2b_s34b_b79k')
        label = 'laion' if lb.OUT_ROOT == 'laion2b' else lb.OUT_ROOT
    out = args.out_dir or b.ISSUE / f'outputs/retrieval_r5_rneg5/{label}_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = b.ISSUE / f'outputs/retrieval_mqrr_cv/cache_{label}'  # reuse the same gallery cache as the other script
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.backbone == 'openai':
        from quickgelu_model import clip_model
        model, prep, tok = clip_model(device)
        c = global_reference('openai', args.global_calibration)
    else:
        model, prep, tok = lb.clip_model(device)
        c = (global_reference('laion', args.global_calibration) if args.backbone == 'laion' else
             json.loads((b.ISSUE / f'outputs/{lb.OUT_ROOT}/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold'])
    print(f'boundary c = {c}', flush=True)
    ns, nt = load_negsplit(str(Path(args.checkpoint)), device=device)
    environment = runtime_metadata(args.checkpoint)
    (out / 'environment.json').write_text(json.dumps(environment, indent=2))
    (out / 'protocol.json').write_text(json.dumps(dict(
        backbone=args.backbone, checkpoint_sha256=environment['checkpoint_sha256'],
        lambda_fixed=LAMBDA, global_boundary=c, datasets=datasets, topk=50,
        gate='per-view eligible training-fold top-50 scores; torch sample SD',
        fusion='mean of two ordinal ranks; strict-better target-rank convention',
        native_baseline='raw caption, one template, same gallery',
        calibration_sha256=file_sha256(args.global_calibration), seed=0,
        precision='float32; matmul and cuDNN TF32 disabled'), indent=2))
    rng = np.random.default_rng(0)
    rows_out = []

    # Consume the COCO permutation even for MSR-VTT-only runs, preserving the
    # manuscript's RNG sequence independently of the requested dataset subset.
    coco_ids = sorted(pd.read_csv(b.ROOT / 'retrieval/COCO.csv').image_id.astype(int))
    image_fold = rng.permutation(len(coco_ids)) % FOLDS

    if 'coco' in datasets:
        neg = pd.read_csv(b.ROOT / 'retrieval/COCO.csv')
        orig = pd.read_csv(b.ROOT / 'retrieval/COCO-original.csv')
        assert list(neg.image_id) == list(orig.image_id), 'COCO.csv and COCO-original.csv must be row-aligned'
        neg_caps = [ast.literal_eval(x) for x in neg.captions]
        orig_caps = [ast.literal_eval(x) for x in orig.captions]
        assert all(len(a) == len(o) for a, o in zip(neg_caps, orig_caps)), 'caption counts must match per row'
        rows = [(a, o, int(neg.image_id.iloc[i])) for i, (al, ol) in enumerate(zip(neg_caps, orig_caps)) for a, o in zip(al, ol)]
        ids = sorted(neg.image_id.astype(int))
        lookup = {x: i for i, x in enumerate(ids)}
        targets = np.array([lookup[r[2]] for r in rows])
        gallery = image_gallery(ids, model, prep, device, cache_dir / 'coco_gallery.pt').to(device)

        r5 = metrics(ranks_for_captions([r[1] for r in rows], targets, gallery, model, tok, device))
        native = metrics(ranks_for_captions([r[0] for r in rows], targets, gallery, model, tok, device))
        base, cv = negated_leak_free('COCO', [r[0] for r in rows], targets, image_fold[targets], gallery, model, tok, ns, nt, c, device, out / 'coco')
        rows_out.append(dict(dataset='COCO', R1_original=r5['R1'], R5_original=r5['R5'], R5_base_negated=base['R5'], R5_corrected_negated=cv['R5'],
                             R1_base_negated=base['R1'], R1_corrected_negated=cv['R1'],
                             R1_native_negated=native['R1'], R5_native_negated=native['R5']))
        print(rows_out[-1], flush=True)
        pd.DataFrame(rows_out).to_csv(out / 'summary.csv', index=False)

    if 'msrvtt' in datasets:
        neg = pd.read_csv(b.ROOT / 'retrieval/MSRvtt.csv')
        orig = pd.read_csv(b.ROOT / 'retrieval/MSRvtt-original.csv')
        assert list(neg.image_id) == list(orig.image_id), 'MSRvtt.csv and MSRvtt-original.csv must be row-aligned'
        neg_caps = [str(ast.literal_eval(x)[0]) for x in neg.captions]
        orig_caps = [str(ast.literal_eval(x)[0]) for x in orig.captions]
        targets = np.arange(len(neg_caps))
        folds = rng.permutation(len(neg_caps)) % FOLDS
        root = NEAT / 'raw_data/videos/TestVideo'
        paths = [resolve_video(str(x), str(root)) for x in neg.filepath]
        gallery = video_gallery(paths, model, prep, device, cache_dir / 'msrvtt_gallery.pt').to(device)

        r5 = metrics(ranks_for_captions(orig_caps, targets, gallery, model, tok, device))
        native = metrics(ranks_for_captions(neg_caps, targets, gallery, model, tok, device))
        base, cv = negated_leak_free('MSR-VTT', neg_caps, targets, folds, gallery, model, tok, ns, nt, c, device, out / 'msrvtt')
        rows_out.append(dict(dataset='MSR-VTT', R1_original=r5['R1'], R5_original=r5['R5'], R5_base_negated=base['R5'], R5_corrected_negated=cv['R5'],
                             R1_base_negated=base['R1'], R1_corrected_negated=cv['R1'],
                             R1_native_negated=native['R1'], R5_native_negated=native['R5']))
        print(rows_out[-1], flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(out / 'summary.csv', index=False)
    print(df.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
