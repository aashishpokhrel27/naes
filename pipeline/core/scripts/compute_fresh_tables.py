"""Compute FRESH Table 1 (native CLIP MCQ/retrieval gap) and Table 3 (MCQ with
NAES independent + NAES conditioned scoring, fixed lambda=0.3) numbers from raw
images and a given NegSplit checkpoint.

This is NOT load_matched() / fixed03_matched_mcq_inputs.py. That script replays
pre-cached CLIP feature/evidence arrays and ASSERTS the result matches an old
cached "expected" file to within 2e-7-3e-6 -- it exists to verify bit-for-bit
reproducibility of one specific historical run, and will raise AssertionError
on any genuinely new checkpoint's output. This script performs every step
fresh: it extracts CLIP features from raw COCO/VOC images, fits the external
CC3M presence calibration fresh, decomposes captions with the --checkpoint you
give it, computes grounded vectors / calibrated evidence / NAES scores fresh,
applies the fixed lambda=0.3 hybrid correction, and reports accuracy -- with NO
comparison against any old cached "expected" array. It is based directly on
the already-fresh-compute pattern in gather_nov4_mcq_examples.py and
score_custom_mcq_example.py (Review/Issue 1 Fixes/scripts/), which already do
exactly this for figure-example gathering; this script generalizes that same
pipeline into a results table over the full COCO-MCQ and VOC2007-MCQ sets.

Table 4 (retrieval R@1/R@5/R-Neg@1/R-Neg@5) is already fresh-compute in
retrieval_r5_and_rneg5.py (also in this directory) -- it takes --checkpoint,
extracts/encodes everything from raw captions and a cached image gallery, and
contains no assertion against an old "expected" npz. Use that script directly
for Table 4; this script does not duplicate it.

Usage:
  python compute_fresh_tables.py --checkpoint ../../negsplit/checkpoints/negsplit-scratch \
      --backbone openai --device cuda --datasets coco,voc \
      --out-dir outputs/fresh_tables/openai_scratch
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from naes_review_controls import encode, metadata, score
from research_next import load, external, calibrated_evidence
from research_next_features import extract, evidence, grounded_vectors
from mcq_hybrid_pool_backbones import ROUTE
from negsplit import load_negsplit, parse_captions
from order_neutral_eval import metrics as order_metrics, smoke_checks
from mcq_held_out_minimal import resolve
from laion2b_mcq_ensemble import texts_for
from ktn_paper_control import concept_features
from paper_protocol import CALIBRATION, global_reference, fixed_mcq_correction, file_sha256, runtime_metadata

TYPE_ROW = ['positive', 'hybrid', 'negative']
TYPE_LABEL = {'positive': 'Pos.', 'hybrid': 'Hyb.', 'negative': 'Neg.-only'}


def mcq_table(ds, backbone, checkpoint, device, workers=4, calibration=CALIBRATION, out_dir=None):
    """Fresh compute for one MCQ dataset ('coco' or 'voc'): plain CLIP (Table 1),
    NAES independent, and NAES conditioned (pool) scoring (Table 3), each at
    fixed lambda=0.3. No comparison against any cached 'expected' array."""
    bar = tqdm(total=7, desc=f'{backbone}-{ds.upper()}-MCQ', leave=True)

    model, prep, tok = load(backbone)
    for p in model.parameters():
        p.requires_grad_(False)
    concepts = concept_features(b.NAMES, model, tok, device)

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: external calibration')
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    extframe = pd.read_csv(src / 'external_scores.csv')
    extpaths = sorted(extframe.image_path.unique())
    ext = extract(extpaths, model, prep, backbone, 'external', workers)
    fits, _ = external(backbone, ext, concepts, model, tok)
    del ext
    grounded_ref = json.loads((b.ISSUE / f'outputs/research_next/{backbone}/grounded_reference/calibrators.json').read_text())
    reference = grounded_ref['crops']
    boundary = reference['threshold']
    hybrid_boundary = global_reference(backbone, calibration)
    bar.update(1)

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: extracting crop features')
    oldbank = torch.load(b.ISSUE / f'outputs/localized_reflection/{backbone}/{ds}_evidence.pt',
                          weights_only=False, map_location='cpu')
    features = extract(oldbank['paths'], model, prep, backbone, ds, workers)
    paths = features['paths']
    lookup = {p: i for i, p in enumerate(paths)}
    raw, locations, neighbors = evidence(features, concepts.numpy())
    original_images = features['original']
    bar.update(1)

    original = torch.load(b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)['rows']
    captions = [r['caption'] for r in original]
    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: NegSplit decomposition')
    ns, nt = load_negsplit(str(checkpoint), device=device)
    parsed = parse_captions(captions, ns, nt, device=device)  # has its own nested tqdm bar ("  negsplit")
    del ns, nt
    rows = [dict(r, negsplit=p, caption_type=ROUTE[p['route']]) for r, p in zip(original, parsed)]
    kinds, pos, neg = metadata(rows)
    n = len(rows) // 4
    gt = np.array([r['correct_answer'] for r in rows[::4]])
    types = np.array([r['correct_answer_template'] for r in rows[::4]])
    bar.update(1)

    root = str(pcf.NEAT / 'raw_data/images/val2017' if ds == 'coco' else pcf.NEAT)
    qi = np.array([lookup[str(Path(resolve(r['image_path'], root)).resolve())] for r in rows[::4]])
    flatqi = np.repeat(qi, 4)
    scale = float(model.logit_scale.exp())

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: plain CLIP scoring')
    # Matched native CLIP uses the original image, without flip ensembling.
    raw_text = encode([r['caption'] for r in rows], model, tok, device).reshape(n, 4, -1)
    plain_clip = (raw_text * original_images[qi, None, :]).sum(-1).numpy()
    plain_scores = np.stack([plain_clip, plain_clip], axis=1)  # (n, 2 views, 4) for order_neutral_eval
    bar.update(1)

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: NAES scoring')
    # Full method: crop-grounded native scoring.
    tf = encode(texts_for(rows, 2, 'positive'), model, tok, device).reshape(n * 4, 2, -1)
    pp = [p for group in pos for p in group]
    relevance = grounded_vectors(features, flatqi, pp, concepts, scale, 'crops', device)
    native = (tf * relevance[:, None]).sum(-1).reshape(n, 4, 2).permute(0, 2, 1).numpy()
    evidence_concept = calibrated_evidence(raw['crop_centered'][qi], fits['crop_centered'], reference)
    stand_base = score(native, kinds, pos, neg, evidence_concept, boundary, 'standalone')
    pool_base = score(native, kinds, pos, neg, evidence_concept, boundary, 'current')
    bar.update(1)

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: fixed-lambda hybrid correction')
    # 5-fold CV ids for the fixed-lambda hybrid correction, as elsewhere in the pipeline.
    kfold = b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5'
    fold_ids = np.full(n, -1, dtype=int)
    seen = np.zeros(n, dtype=int)
    for fold in range(5):
        val_idx = np.array(json.loads((kfold / f'fold{fold}.json').read_text())['val_row_idx'])
        fold_ids[val_idx] = fold
        seen[val_idx] += 1
        train_idx = np.setdiff1d(np.arange(n), val_idx)
        if set(qi[val_idx]) & set(qi[train_idx]):
            raise ValueError(f'{ds}: image leakage across fold {fold}')
    if not np.all(seen == 1):
        raise ValueError(f'{ds}: fold files must cover every question exactly once')

    phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
    unique_phrases = sorted({ph for ph in phrases if ph})
    pidx = {ph: i for i, ph in enumerate(unique_phrases)}
    denied_concepts = encode([f'a photo of a {ph}' for ph in unique_phrases], model, tok, device) if unique_phrases else None
    e_arr = np.full((n, 4), np.nan)
    if unique_phrases:
        sims = (original_images[qi].float() @ denied_concepts.T).numpy()
        for i, ph in enumerate(phrases):
            if ph:
                e_arr[i // 4, i % 4] = sims[i // 4, pidx[ph]]

    stand, gate_records = fixed_mcq_correction(stand_base, native, e_arr, fold_ids, hybrid_boundary)
    pool, _ = fixed_mcq_correction(pool_base, native, e_arr, fold_ids, hybrid_boundary)
    if out_dir:
        audit = Path(out_dir) / backbone / ds
        audit.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(gate_records).to_csv(audit / 'gate_moments.csv', index=False)
        (audit / 'protocol.json').write_text(json.dumps(dict(
            lambda_fixed=0.3, global_boundary=hybrid_boundary, localized_boundary=boundary,
            baseline_image='original', denied_evidence_image='original', permutations=24,
            gate='eligible training-fold crop-native scores; numpy population SD; per backbone/checkpoint',
            calibration_sha256=file_sha256(calibration), checkpoint=str(checkpoint),
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32), indent=2))
        (audit / 'parses.json').write_text(json.dumps(parsed))
        np.savez_compressed(audit / 'scores.npz', plain_clip=plain_scores,
                            native=native, denied_evidence=e_arr,
                            independent=stand, conditioned=pool)
    bar.update(1)

    bar.set_description(f'{backbone}-{ds.upper()}-MCQ: computing accuracy')
    plain_rec, plain_ok = order_metrics(plain_scores, gt, types)
    stand_rec, stand_ok = order_metrics(stand, gt, types)
    pool_rec, pool_ok = order_metrics(pool, gt, types)
    if out_dir:
        np.savez_compressed(audit / 'question_accuracy.npz', gt=gt, types=types,
                            fold=fold_ids, plain_clip=plain_ok, independent=stand_ok, conditioned=pool_ok)
    bar.update(1)
    bar.close()

    def row(method, rec):
        return dict(backbone=backbone, dataset=ds.upper() + '-MCQ', method=method,
                    Pos=round(rec['positive'], 1), **{'Neg.-only': round(rec['negative'], 1)},
                    Hyb=round(rec['hybrid'], 1), Overall=round(rec['uniform'], 1), n=rec['n'])

    return [
        row('Plain CLIP (measured)', plain_rec),
        row('Ours (1) NAES independent, lambda=0.3', stand_rec),
        row('Ours (2) NAES conditioned, lambda=0.3', pool_rec),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='freshly-trained NegSplit checkpoint directory')
    ap.add_argument('--backbone', default='openai,laion',
                     help="comma-separated, from {'openai','laion'}; default evaluates both "
                          "(OpenAI CLIP ViT-B/32 QuickGELU and LAION-2B CLIP ViT-B/32) in one run")
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--datasets', default='coco,voc', help='comma-separated: coco,voc')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', default=None, help='where to write fresh_table1_table3.csv (printed either way)')
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION,
                    help='external global-presence reference JSON; defaults to manuscript references')
    args = ap.parse_args()

    backbones = [b.strip() for b in args.backbone.split(',') if b.strip()]
    for bb in backbones:
        if bb not in ('openai', 'laion'):
            raise ValueError(f"--backbone entries must be 'openai' or 'laion', got {bb!r}")

    smoke_checks()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but unavailable')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'environment.json').write_text(json.dumps(runtime_metadata(args.checkpoint), indent=2))

    all_rows = []
    for backbone in backbones:
        for ds in args.datasets.split(','):
            ds = ds.strip()
            if not ds:
                continue
            all_rows.extend(mcq_table(ds, backbone, args.checkpoint, args.device, args.workers,
                                      args.global_calibration, args.out_dir))
            if args.out_dir:
                out = Path(args.out_dir)
                out.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(all_rows).to_csv(out / 'fresh_table1_table3.csv', index=False)
                print(f'\nSaved completed results through {backbone}/{ds}', flush=True)

    df = pd.DataFrame(all_rows)
    cols = ['backbone', 'dataset', 'method', 'Pos', 'Neg.-only', 'Hyb', 'Overall', 'n']
    df = df[cols]
    print('\n=== Fresh Table 1 / Table 3 (MCQ accuracy %, checkpoint = {}) ==='.format(args.checkpoint), flush=True)
    print(df.to_string(index=False), flush=True)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / 'fresh_table1_table3.csv'
        df.to_csv(csv_path, index=False)
        print(f'\nWrote {csv_path}', flush=True)


if __name__ == '__main__':
    main()
