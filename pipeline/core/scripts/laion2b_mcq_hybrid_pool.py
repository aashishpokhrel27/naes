"""Pool-standardized scores for hybrid (and positive) candidates, LAION-2B ViT-B/32 MCQ.

Candidate-conditioned NAES builds a signed support C_k for every candidate from the image-concept evidence of the whole
pool, standardizes it, and maps it onto the native score scale, but it only WRITES that score for resolved
negation-only candidates; hybrid and positive candidates keep their native CLIP score. This tests using the same
pool-standardized score for the other candidates. Nothing is fitted; the base is the K=2 positive-view result.

  replace_hybrid           hybrid candidates take their pool-standardized score in both views
  replace_hybrid_positive  hybrid and positive candidates take it (object-only evidence for every option)
  fuse_hybrid_view         native views kept; a third view ranks candidates with hybrid ones pool-standardized
  fuse_all_view            native views kept; a third view ranks every candidate by its pool-standardized score

Questions where the pool target is undefined (fewer than two distinct resolved concepts, or no spread in the claims)
keep their base scores in every variant. The target is the same quantity correct_bare_naes uses; it is asserted equal
to NAES's own output on negation-only candidates.

  python laion2b_mcq_hybrid_pool.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch
Output: outputs/laion2b/mcq_hybrid_pool_{tag}/results.csv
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
from naes_review_controls import encode, metadata, score
from laion2b_mcq import ROUTE, image_features
from laion2b_mcq_ensemble import texts_for
from mcq_held_out_minimal import resolve
from presence_calibration_factorial import NEAT

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402

ISSUE = b.ISSUE
EPS = 1e-6


def pool_targets(native, kinds, pos, neg, objects):
    """(n, 2, 4) pool-standardized score for every candidate (NaN where undefined) and a (n,) validity mask."""
    target = np.full(native.shape, np.nan)
    valid = np.zeros(len(native), bool)
    for q in range(len(native)):
        t = kinds[q]
        positive = [tuple(dict.fromkeys(a)) if t[j] != 'pure_negative' else () for j, a in enumerate(pos[q])]
        negative = [tuple(dict.fromkeys(x)) if t[j] != 'positive_only' else () for j, x in enumerate(neg[q])]
        concepts = set(k for g in positive + negative for k in g)
        if len(concepts) < 2:
            continue
        obj = objects[q]
        center = np.mean([obj[k] for k in concepts])
        claims = np.array([np.mean([obj[k] - center for k in pp] + [center - obj[k] for k in nn]) if (pp or nn) else 0.
                           for pp, nn in zip(positive, negative)])
        spread = claims.std()
        if spread <= EPS:
            continue
        z = (claims - claims.mean()) / spread
        a = native[q]
        target[q] = a.mean(axis=1, keepdims=True) + np.maximum(a.std(axis=1, keepdims=True), EPS) * z[None, :]
        valid[q] = True
    return target, valid


def acc(pred, gt, mask):
    return 100 * (pred[mask] == gt[mask]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = ISSUE / f'outputs/laion2b/mcq_hybrid_pool_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = ISSUE / 'outputs/laion2b/cache'
    c = json.loads((ISSUE / 'outputs/laion2b/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']

    model, prep, tok = lb.clip_model(device)
    ns_model, ns_tok = load_negsplit(str(Path(args.checkpoint)), device=device)
    concepts = encode(['a photo of a ' + n for n in b.NAMES], model, tok, device)

    records = []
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
        gt = np.array([r['correct_answer'] for r in rows[::4]])
        types = np.array([r['correct_answer_template'] for r in rows[::4]])
        allq = np.ones(n, bool)

        tf = encode(texts_for(rows, 2, 'positive'), model, tok, device).reshape(n, 4, 2, -1).permute(0, 2, 1, 3)
        native = (tf * images[qi, None, None, :]).sum(-1).numpy()
        naes = score(native, kinds, pos, neg, objects, c)
        target, valid = pool_targets(native, kinds, pos, neg, objects)

        # the pool target must equal NAES's own output on resolved negation-only candidates
        bare = (kinds == 'pure_negative') & valid[:, None] & np.array([[len(neg[q][j]) > 0 for j in range(4)] for q in range(n)])
        worst = float(np.nanmax(np.abs(np.where(bare[:, None, :], target - naes, 0.0))))
        print(f'{ds}: pool target defined for {int(valid.sum())}/{n} questions; max |target - NAES| on negation-only = {worst:.2e}', flush=True)
        assert worst < 1e-5

        hyb = (kinds == 'hybrid') & valid[:, None]
        nonneg = (kinds != 'pure_negative') & valid[:, None]
        everyone = np.broadcast_to(valid[:, None], (n, 4))
        variants = {
            'base_K2_positive': naes,
            'replace_hybrid': np.where(hyb[:, None, :], target, naes),
            'replace_hybrid_positive': np.where(nonneg[:, None, :], target, naes),
            'fuse_hybrid_view': np.concatenate([naes, np.where(hyb[:, None, :], target, naes).mean(1, keepdims=True)], axis=1),
            'fuse_all_view': np.concatenate([naes, np.where(everyone[:, None, :], target, naes).mean(1, keepdims=True)], axis=1),
        }
        base = b.rank_predict(naes)
        for name, views in variants.items():
            pred = b.rank_predict(views)
            rec = dict(dataset=ds, variant=name, overall=acc(pred, gt, allq))
            for t in ['positive', 'negative', 'hybrid']:
                rec[t] = acc(pred, gt, types == t)
            rec['fixed'] = int(((pred == gt) & (base != gt)).sum())
            rec['broken'] = int(((pred != gt) & (base == gt)).sum())
            records.append(rec)
            print(rec, flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / 'results.csv', index=False)
    print(df.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
