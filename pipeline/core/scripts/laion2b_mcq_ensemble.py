"""Prompt ensembling for positive queries in candidate-conditioned NAES (LAION-2B ViT-B/32, MCQ).

The adopted method scores each candidate under two views (the text as is, and "a photo of " + text) and fuses
per-view ranks. Positive-only candidates currently use the raw caption in BOTH views, so only hybrid affirmative
remainders get the second template. Here the number of views K is raised by wrapping the text in the first K
templates of A_TEMPLATES_EXT (the same template list the paper's hybrid view already draws from):

  {}, a photo of {}, a picture showing {}, an image of {}, a photograph of {}, a scene showing {},
  a cropped photo of {}, a snapshot of {}

Modes
  base               current method (K=2; positive-only caption raw in both views)
  positive_K         positive-only candidates use K templates; hybrid remainders cycle through the first two
  positive_hybrid_K  positive-only candidates and hybrid affirmative remainders both use K templates
Negation-only candidates keep their raw caption in every view (NAES replaces the score from the image-concept
similarities, so the caption view is irrelevant to the final score). Fusion is the unchanged per-view rank average.
Candidate-conditioned NAES does not depend on c; no parameter is fitted here. All K are reported (no selection).

  python laion2b_mcq_ensemble.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch
Output: outputs/laion2b/mcq_ensemble_{tag}/results.csv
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
from laion2b_mcq import ROUTE, image_features
from mcq_held_out_minimal import A_TEMPLATES_EXT, _wrap, resolve
from presence_calibration_factorial import NEAT

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402

ISSUE = b.ISSUE
KS = [2, 3, 4, 6, 8]


def texts_for(rows, k, mode):
    out = []
    for r in rows:
        kind = r['caption_type']
        for v in range(k):
            if kind == 'hybrid':
                t = _wrap(r['negsplit']['affirmed'], A_TEMPLATES_EXT[v if mode == 'positive_hybrid' else v % 2])
            elif kind == 'positive_only':
                t = _wrap(r['caption'], A_TEMPLATES_EXT[v])
            else:
                t = r['caption']
            out.append(t if t else '.')
    return out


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
    out = ISSUE / f'outputs/laion2b/mcq_ensemble_{args.tag}'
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

        def run(name, k, texts):
            tf = encode(texts, model, tok, device).reshape(n, 4, k, -1).permute(0, 2, 1, 3)
            native = (tf * images[qi, None, None, :]).sum(-1).numpy()  # (n, k, 4)
            pred = b.rank_predict(score(native, kinds, pos, neg, objects, c))
            rec = dict(dataset=ds, mode=name, k=k, overall=acc(pred, gt, allq))
            for t in ['positive', 'negative', 'hybrid']:
                rec[t] = acc(pred, gt, types == t)
            records.append(rec)
            print(rec, flush=True)
            return pred

        base_pred = run('base', 2, native_texts(rows))
        for mode in ['positive', 'positive_hybrid']:
            for k in KS:
                pred = run(f'{mode}_{k}', k, texts_for(rows, k, mode))
                records[-1]['fixed'] = int(((pred == gt) & (base_pred != gt)).sum())
                records[-1]['broken'] = int(((pred != gt) & (base_pred == gt)).sum())

    df = pd.DataFrame(records)
    df.to_csv(out / 'results.csv', index=False)
    print(df.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
