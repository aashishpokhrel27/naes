"""Pool-standardized hybrid scores (replace_hybrid) across backbones, checkpoints and bases, with paired intervals.

replace_hybrid: candidate-conditioned NAES also writes its pool-standardized score for hybrid candidates (it writes it
only for negation-only candidates in the adopted method). See laion2b_mcq_hybrid_pool.py for the definition and the
exactness check against NAES's own output. Nothing is fitted.

Backbones
  openai  OpenAI ViT-B/32 QuickGELU (the paper's headline backbone), boundary c = 0.22004440789527946 (unused by
          candidate-conditioned NAES apart from fallbacks), cached image/concept features from professor2_critical
  laion   LAION-2B ViT-B/32 (laion2b_s34b_b79k), boundary = the LAION refit
Bases (native view construction)
  paper_native   the adopted native views: positive captions raw in both views, hybrid remainders in two views
  K2_positive    positive captions also get the second template (the ensembling result)

Each row also carries a 95% paired cluster-bootstrap interval for the accuracy change (clusters = images, 2000 draws).

  python mcq_hybrid_pool_backbones.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch --backbone openai
Output: outputs/hybrid_pool/{backbone}_{tag}/results.csv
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
from ecpr_review_controls import encode, metadata, native_texts, score
from laion2b_mcq_ensemble import texts_for
from laion2b_mcq_hybrid_pool import acc, pool_targets

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402

ISSUE = b.ISSUE
ROUTE = {'bare': 'pure_negative', 'hybrid': 'hybrid', 'positive': 'positive_only'}
OPENAI_C = 0.22004440789527946


def paired_ci(delta, clusters, draws=2000, seed=0):
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=delta, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        pick = rng.integers(0, len(ids), len(ids))
        boot.append(100 * sums[pick].sum() / counts[pick].sum())
    return np.percentile(boot, [2.5, 97.5])


def load_backbone(name, device):
    if name == 'openai':
        from quickgelu_model import clip_model
        model, _, tok = clip_model(device)
        concepts = torch.load(ISSUE / 'outputs/professor2_critical/quickgelu/concepts.pt', weights_only=True)
        return model, tok, concepts, OPENAI_C, lambda ds, paths: torch.load(
            ISSUE / f'outputs/professor2_critical/quickgelu/{ds}_images.pt', weights_only=True).float()
    if name in ('negclip', 'negclip_negfull'):
        import os
        os.environ['NEGCLIP_CKPT'] = name
        import local_ckpt_backbone as lb
        from laion2b_mcq import image_features
        from mcq_held_out_minimal import resolve
        from presence_calibration_factorial import NEAT
        model, prep, tok = lb.clip_model(device)
        concepts = encode(['a photo of a ' + n for n in b.NAMES], model, tok, device)
        c = json.loads((ISSUE / f'outputs/{lb.OUT_ROOT}/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']

        def images(ds, paths):
            resolved = [resolve(p, str(NEAT / 'raw_data/images/val2017' if ds == 'coco' else NEAT)) for p in paths]
            return image_features(resolved, model, prep, device, ISSUE / f'outputs/{lb.OUT_ROOT}/cache/{ds}_images.pt')
        return model, tok, concepts, c, images
    import laion2b_backbone as lb
    from laion2b_mcq import image_features
    from mcq_held_out_minimal import resolve
    from presence_calibration_factorial import NEAT
    model, prep, tok = lb.clip_model(device)
    concepts = encode(['a photo of a ' + n for n in b.NAMES], model, tok, device)
    c = json.loads((ISSUE / f'outputs/{lb.OUT_ROOT}/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']

    def images(ds, paths):
        resolved = [resolve(p, str(NEAT / 'raw_data/images/val2017' if ds == 'coco' else NEAT)) for p in paths]
        return image_features(resolved, model, prep, device, ISSUE / f'outputs/{lb.OUT_ROOT}/cache/{ds}_images.pt')
    return model, tok, concepts, c, images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--backbone', choices=['openai', 'laion'], required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    import laion2b_backbone as lb
    label = 'openai' if args.backbone == 'openai' else lb.OUT_ROOT  # LAION-2B keeps the name 'laion'
    label = 'laion' if label == 'laion2b' else label
    out = ISSUE / f'outputs/hybrid_pool/{label}_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)

    model, tok, concepts, c, get_images = load_backbone(args.backbone, device)
    ns_model, ns_tok = load_negsplit(str(Path(args.checkpoint)), device=device)

    records = []
    for ds in ['coco', 'voc']:
        rows = torch.load(ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)['rows']
        n = len(rows) // 4
        paths = sorted({r['image_path'] for r in rows})
        lookup = {p: i for i, p in enumerate(paths)}
        qi = np.array([lookup[r['image_path']] for r in rows[::4]])
        images = get_images(ds, paths)
        assert len(images) == len(paths)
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

        for base_name, texts in [('paper_native', native_texts(rows)), ('K2_positive', texts_for(rows, 2, 'positive'))]:
            tf = encode(texts, model, tok, device).reshape(n, 4, 2, -1).permute(0, 2, 1, 3)
            native = (tf * images[qi, None, None, :]).sum(-1).numpy()
            ecpr = score(native, kinds, pos, neg, objects, c)
            target, valid = pool_targets(native, kinds, pos, neg, objects)
            bare = (kinds == 'pure_negative') & valid[:, None] & np.array([[len(neg[q][j]) > 0 for j in range(4)] for q in range(n)])
            worst = float(np.nanmax(np.abs(np.where(bare[:, None, :], target - ecpr, 0.0))))
            assert worst < 1e-5, f'pool target differs from NAES output ({worst})'
            hyb = (kinds == 'hybrid') & valid[:, None]
            base_pred = b.rank_predict(ecpr)
            new_pred = b.rank_predict(np.where(hyb[:, None, :], target, ecpr))
            for variant, pred in [('adopted_ecpr', base_pred), ('replace_hybrid', new_pred)]:
                rec = dict(backbone=args.backbone, checkpoint=args.tag, dataset=ds, base=base_name, variant=variant,
                           overall=acc(pred, gt, allq))
                for t in ['positive', 'negative', 'hybrid']:
                    rec[t] = acc(pred, gt, types == t)
                if variant == 'replace_hybrid':
                    delta = (pred == gt).astype(float) - (base_pred == gt).astype(float)
                    lo, hi = paired_ci(delta, qi)
                    rec.update(delta=100 * delta.mean(), delta_ci_lo=lo, delta_ci_hi=hi,
                               fixed=int(((pred == gt) & (base_pred != gt)).sum()), broken=int(((pred != gt) & (base_pred == gt)).sum()))
                records.append(rec)
                print(rec, flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / 'results.csv', index=False)
    print(df.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
