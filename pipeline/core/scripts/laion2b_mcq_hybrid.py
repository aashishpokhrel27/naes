"""Amplified bidirectional hybrid correction (HYBRID_CORRECTION_FINAL.md) for MCQ with the LAION-2B ViT-B/32 backbone.

    S = A + lam * (c - e_worst) * g(A),   g(A) = sigmoid((A - mu_A) / sigma_A)

A is a hybrid candidate's native score in each of the two views; e_worst is the image's CLIP similarity to
"a photo of a {neg_obj}" with neg_obj taken from NegSplit's free-text denied-object span (open vocabulary,
same identification as the MQRR retrieval correction).

--base candidate (default): negation-only candidates use candidate-conditioned NAES (the headline MCQ setup).
--base standalone         : negation-only candidates use standalone NAES, the pool-free recipe of the doc.

Protocol, as in _tmp_mcq_plainc_uniform_hybrid.py: lam, mu_A and sigma_A are chosen on each fold's TRAIN
portion only, then applied once to that fold's held-out VAL portion. The five VAL slices partition the
dataset, so the pooled held-out predictions are a clean cross-validated accuracy for the full set.

With the candidate-conditioned base the correction interacts with the pool statistics mu_v, sigma_v, so both
orders are reported (post: correct NAES's output; pre: correct native scores, then run NAES). The standalone
base has no pool, so only one order exists.

Standalone NAES is sensitive to the boundary, so --boundaries can report the LAION refit and the OpenAI value.

  python laion2b_mcq_hybrid.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch --base standalone \
      --boundaries laion_refit,openai_c
Output: outputs/laion2b/mcq_hybrid[_standalone]_{tag}/{results.csv,folds.csv}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
import laion2b_backbone as lb
from naes_review_controls import encode, metadata, native_texts, score
from laion2b_mcq import ROUTE, image_features, owlv2_boundary
from mcq_held_out_minimal import resolve
from presence_calibration_factorial import NEAT

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402

ISSUE = b.ISSUE
OPENAI_C = 0.22004440789527946
# LAION cosines live on a different scale than OpenAI's, so the grid is wider than the OpenAI-era one.
LAMBDA_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
TYPES = ['positive', 'negative', 'hybrid']


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def apply_hybrid(views, e_arr, lam, mu_a, sd_a, c):
    """views: (n, 2, 4) scores; e_arr: (n, 4) e_worst for eligible hybrid candidates, NaN elsewhere."""
    eligible = ~np.isnan(e_arr)
    e0 = np.where(eligible, e_arr, 0.0)
    corrected = views + lam * (c - e0)[:, None, :] * sigmoid((views - mu_a) / sd_a)
    return np.where(eligible[:, None, :], corrected, views)


def accuracy(pred, gt, mask):
    return 100 * (pred[mask] == gt[mask]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--base', choices=['candidate', 'standalone'], default='candidate')
    ap.add_argument('--boundaries', default='laion_refit', help='comma list from {laion_refit, openai_c, owlv2_c}')
    ap.add_argument('--out-suffix', default='')
    ap.add_argument('--c', type=float, default=None, help='LAION boundary; default = laion2b_calibrate_c.py output')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    c_laion = args.c
    if c_laion is None:
        c_laion = json.loads((ISSUE / 'outputs/laion2b/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    makers = {'laion_refit': lambda: c_laion, 'openai_c': lambda: OPENAI_C, 'owlv2_c': owlv2_boundary}
    boundaries = {k.strip(): makers[k.strip()]() for k in args.boundaries.split(',')}
    print('base:', args.base, ' boundaries:', boundaries, flush=True)

    variant = 'standalone' if args.base == 'standalone' else 'current'
    orders = ['post'] if args.base == 'standalone' else ['post', 'pre']
    out = ISSUE / f'outputs/laion2b/mcq_hybrid{"_standalone" if args.base == "standalone" else ""}_{args.tag}{args.out_suffix}'
    cache_dir = ISSUE / 'outputs/laion2b/cache'
    out.mkdir(parents=True, exist_ok=True)

    model, prep, tok = lb.clip_model(device)
    ns_model, ns_tok = load_negsplit(str(Path(args.checkpoint)), device=device)
    concepts = encode(['a photo of a ' + n for n in b.NAMES], model, tok, device)

    results, fold_rows = [], []
    for ds in ['coco', 'voc']:
        rows = torch.load(ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)['rows']
        n = len(rows) // 4
        paths = sorted({r['image_path'] for r in rows})
        lookup = {p: i for i, p in enumerate(paths)}
        qi = np.array([lookup[r['image_path']] for r in rows[::4]])
        resolved = [resolve(p, str(NEAT / 'raw_data/images/val2017' if ds == 'coco' else NEAT)) for p in paths]
        images = image_features(resolved, model, prep, device, cache_dir / f'{ds}_images.pt')
        objects = (images @ concepts.T).numpy()[qi]

        with torch.inference_mode():
            parsed = parse_captions([r['caption'] for r in rows], ns_model, ns_tok, device=device)
        for r, p in zip(rows, parsed):
            r['negsplit'] = p
            r['caption_type'] = ROUTE[p['route']]
        kinds, pos, neg = metadata(rows)

        tf = encode(native_texts(rows), model, tok, device).reshape(n, 4, 2, -1).permute(0, 2, 1, 3)
        native = (tf * images[qi, None, None, :]).sum(-1).numpy()  # (n, 2, 4)
        gt = np.array([r['correct_answer'] for r in rows[::4]])
        types = np.array([r['correct_answer_template'] for r in rows[::4]])

        # e_worst for hybrid candidates: open-vocabulary denied-object phrase from NegSplit
        phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
        unique = sorted({ph for ph in phrases if ph})
        pidx = {ph: i for i, ph in enumerate(unique)}
        with torch.inference_mode():
            sims = (images @ encode([f'a photo of a {ph}' for ph in unique], model, tok, device).T).numpy()
        e_arr = np.full((n, 4), np.nan)
        for i, ph in enumerate(phrases):
            if ph:
                e_arr[i // 4, i % 4] = sims[qi[i // 4], pidx[ph]]
        hybrid_eligible = ~np.isnan(e_arr)
        print(f'{ds}: {int(hybrid_eligible.sum())} hybrid candidates with a resolved denied-object phrase', flush=True)

        kfold_dir = b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5'
        allq = np.ones(n, bool)
        for bname, c in boundaries.items():
            naes_views = score(native, kinds, pos, neg, objects, c, variant)  # no hybrid correction
            base_pred = b.rank_predict(naes_views)
            print(f'{ds} [{bname}, c={c:.4f}] {args.base} NAES, no hybrid correction, full-set accuracy {accuracy(base_pred, gt, allq):.2f}', flush=True)

            def views_for(order, lam, mu_a, sd_a):
                if order == 'post':
                    return apply_hybrid(naes_views, e_arr, lam, mu_a, sd_a, c)
                return score(apply_hybrid(native, e_arr, lam, mu_a, sd_a, c), kinds, pos, neg, objects, c, variant)

            for order in orders:
                cv_pred = np.full(n, -1)
                for fold in range(5):
                    val = np.zeros(n, bool)
                    val[np.array(json.loads((kfold_dir / f'fold{fold}.json').read_text())['val_row_idx'])] = True
                    train = ~val
                    tr_a = native[(train[:, None] & hybrid_eligible)[:, None, :].repeat(2, axis=1)]
                    mu_a, sd_a = float(tr_a.mean()), float(max(tr_a.std(), 1e-6))
                    best_lam, best_acc = None, -1.0
                    for lam in LAMBDA_GRID:
                        acc = accuracy(b.rank_predict(views_for(order, lam, mu_a, sd_a)), gt, train)
                        if acc > best_acc:
                            best_lam, best_acc = lam, acc
                    pred = b.rank_predict(views_for(order, best_lam, mu_a, sd_a))
                    cv_pred[val] = pred[val]
                    edge = best_lam in (LAMBDA_GRID[0], LAMBDA_GRID[-1])
                    fold_rows.append(dict(dataset=ds, boundary_name=bname, order=order, fold=fold, lam=best_lam, mu_a=mu_a, sigma_a=sd_a,
                                          train_acc=best_acc, val_acc_corrected=accuracy(pred, gt, val),
                                          val_acc_uncorrected=accuracy(base_pred, gt, val), lam_at_grid_edge=edge))
                    print(f'{ds} [{bname}] {order} fold{fold}: lam={best_lam}{" (GRID EDGE)" if edge else ""} train={best_acc:.2f} '
                          f'val {accuracy(base_pred, gt, val):.2f} -> {accuracy(pred, gt, val):.2f}', flush=True)
                assert (cv_pred >= 0).all()
                rec = dict(dataset=ds, base=args.base, boundary_name=bname, boundary=c, order=order, n=n,
                           uncorrected=accuracy(base_pred, gt, allq), corrected_cv=accuracy(cv_pred, gt, allq),
                           fixed=int(((cv_pred == gt) & (base_pred != gt)).sum()), broken=int(((cv_pred != gt) & (base_pred == gt)).sum()))
                for t in TYPES:
                    m = types == t
                    rec[f'{t}_uncorrected'] = accuracy(base_pred, gt, m)
                    rec[f'{t}_corrected_cv'] = accuracy(cv_pred, gt, m)
                results.append(rec)
                print(rec, flush=True)

    pd.DataFrame(results).to_csv(out / 'results.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out / 'folds.csv', index=False)
    (out / 'metadata.json').write_text(json.dumps(dict(checkpoint=args.checkpoint, laion_tag=lb.TAG, base=args.base,
                                                       boundaries=boundaries, lambda_grid=LAMBDA_GRID), indent=2))
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
