"""COCO-MCQ / VOC2007-MCQ with the LAION-2B ViT-B/32 backbone, frozen NegSplit and NAES.

Mirrors mcq_boundary_sweep_balanced.py (same rows, same NegSplit re-parse, same ecpr_review_controls
score(), same rank_predict) with exactly two changes: the CLIP backbone is laion2b_backbone.clip_model,
and the image/concept features are recomputed with it (cached under outputs/laion2b/cache/).

The boundary c is the LAION-refit value from laion2b_calibrate_c.py. The OpenAI-calibrated c is also
reported as a sensitivity row, since c is backbone-specific.

  python laion2b_mcq.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch --tag scratch
Output: outputs/laion2b/mcq_{tag}/results.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import contextual_step1_eval as b
import laion2b_backbone as lb
from ecpr_review_controls import encode, metadata, native_texts, score
from mcq_held_out_minimal import resolve
from presence_calibration_factorial import NEAT

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402

ISSUE = b.ISSUE
OPENAI_C = 0.22004440789527946
OWLV2_SCHEMES = ISSUE / 'outputs/laion2b/cc3m_presence_calibration_owlv2/schemes.csv'


def owlv2_boundary(scheme='owlv2_any'):
    """LAION boundary refit with OWLv2 labels (laion2b_calibrate_c_owlv2.py); owlv2_any = max confidence over boxes."""
    return float(pd.read_csv(OWLV2_SCHEMES, index_col=0).loc[scheme, 'c'])
ROUTE = {'bare': 'pure_negative', 'hybrid': 'hybrid', 'positive': 'positive_only'}


def image_features(paths, model, prep, device, cache):
    if cache.exists():
        ft = torch.load(cache, weights_only=True).float()
        assert len(ft) == len(paths)
        return ft
    feats = []
    with torch.inference_mode():
        for s in range(0, len(paths), 64):
            x = torch.stack([prep(Image.open(p).convert('RGB')) for p in paths[s:s + 64]]).to(device)
            feats.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu())
            if s % 1024 == 0:
                print(f'  images {s}/{len(paths)}', flush=True)
    ft = torch.cat(feats)
    torch.save(ft, cache)
    return ft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='scratch')
    ap.add_argument('--c', type=float, default=None, help='LAION boundary; default = laion2b_calibrate_c.py output')
    ap.add_argument('--boundaries', default='laion_refit,openai_c', help='comma list from {laion_refit, openai_c, owlv2_c}')
    ap.add_argument('--out-suffix', default='')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    c = args.c
    if c is None:
        c = json.loads((ISSUE / f'outputs/{lb.OUT_ROOT}/cc3m_presence_calibration/calibrators.json').read_text())['global_clip']['threshold']
    makers = {'laion_refit': lambda: c, 'openai_c': lambda: OPENAI_C, 'owlv2_c': owlv2_boundary}
    boundaries = {k.strip(): makers[k.strip()]() for k in args.boundaries.split(',')}
    print('boundaries:', boundaries, flush=True)

    cache_dir = ISSUE / f'outputs/{lb.OUT_ROOT}/cache'
    out = ISSUE / f'outputs/{lb.OUT_ROOT}/mcq_{args.tag}{args.out_suffix}'
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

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

        print(f'{ds}: encoding {len(paths)} images with LAION-2B', flush=True)
        images = image_features(resolved, model, prep, device, cache_dir / f'{ds}_images.pt')
        objects = (images @ concepts.T).numpy()[qi]

        with torch.inference_mode():
            parsed = parse_captions([r['caption'] for r in rows], ns_model, ns_tok, device=device)
        for r, p in zip(rows, parsed):
            r['negsplit'] = p
            r['caption_type'] = ROUTE[p['route']]
        kinds, pos, neg = metadata(rows)

        tf = encode(native_texts(rows), model, tok, device).reshape(n, 4, 2, -1).permute(0, 2, 1, 3)
        native = (tf * images[qi, None, None, :]).sum(-1).numpy()
        raw = encode([r['caption'] or '.' for r in rows], model, tok, device).reshape(n, 4, -1)
        plain = (raw * images[qi, None, :]).sum(-1).numpy().argmax(-1)

        gt = np.array([r['correct_answer'] for r in rows[::4]])
        types = np.array([r['correct_answer_template'] for r in rows[::4]])

        def record(method, name, bval, pred):
            rec = dict(dataset=ds, method=method, boundary_name=name, boundary=bval, n=n,
                       overall=100 * (pred == gt).mean())
            for t in ['positive', 'negative', 'hybrid']:
                use = types == t
                rec[t] = 100 * (pred[use] == gt[use]).mean() if use.any() else float('nan')
            records.append(rec)

        record('plain_clip', '--', float('nan'), plain)
        for name, bval in boundaries.items():
            record('standalone_ecpr', name, bval, b.rank_predict(score(native, kinds, pos, neg, objects, bval, 'standalone')))
            record('candidate_conditioned_ecpr', name, bval, b.rank_predict(score(native, kinds, pos, neg, objects, bval)))
        print(ds, 'done', flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / 'results.csv', index=False)
    (out / 'metadata.json').write_text(json.dumps(dict(checkpoint=args.checkpoint, laion_tag=lb.TAG, boundaries=boundaries), indent=2))
    print(df.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
