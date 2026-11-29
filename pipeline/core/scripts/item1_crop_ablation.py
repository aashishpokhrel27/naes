"""Reviewer item 1: isolate crop grounding from decomposition and NAES.

Seven-row ladder, using fixed lambda=0.3 where applicable:
  A  global image vector,       full caption,          native scoring   (= Templated CLIP, correct image)
  B  crop-grounded image vector, full caption,          native scoring   (NO NegSplit, NO NAES)
  C0 crop-grounded image vector, affirmative remainder, native scoring
  C  C0 plus fixed hybrid correction
  D  C plus independent NAES reflection
  D2 pool-centered reflection control
  E  full conditioned NAES

Row B needs a per-candidate grounding category without NegSplit in the loop. We use the
same lexical category matcher (contextual_step1_eval.categories, pure string matching,
no negation awareness) applied to the RAW FULL CAPTION regardless of its structure --
this isolates "attend crops toward whatever COCO categories are literally mentioned"
from "attend crops toward NegSplit's negation-aware affirmed category," which is
exactly the A-vs-B / B-vs-C contrast the reviewer is asking for.

The D/E endpoints share original-image denied-phrase evidence, external global
references, and freshly computed unlabeled gate moments with compute_fresh_tables.py.
A/B/C0 have no hybrid correction. No historical expected results are required.

Reports overall + per-type (positive/hybrid/negation-only) uniform-order accuracy at each
row, plus paired image-cluster bootstrap 95% CIs for each adjacent-row delta.
The default is 10,000 cluster resamples, matching the manuscript's protocol.

Usage:
  python item1_crop_ablation.py --checkpoint /path/to/checkpoint --dataset coco --backbone openai --device cuda \
      --out-dir ./outputs/item1_crop_ablation/coco
  python item1_crop_ablation.py --checkpoint /path/to/checkpoint --dataset voc --backbone openai --device cuda \
      --out-dir ./outputs/item1_crop_ablation/voc
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from naes_review_controls import encode, metadata, score
from research_next import load, external, calibrated_evidence
from research_next_features import extract, evidence, grounded_vectors
from mcq_hybrid_pool_backbones import ROUTE
from negsplit import load_negsplit, parse_captions
from order_neutral_eval import metrics as om_metrics, correctness, smoke_checks
from mcq_held_out_minimal import resolve, A_TEMPLATES_EXT, _wrap
from laion2b_mcq_ensemble import texts_for
from ktn_paper_control import concept_features
from naes_design_control_fixed_lambda import pool_center
from paper_protocol import (CALIBRATION, global_reference, fixed_mcq_correction,
                            paired_cluster_interval, require_inputs, checkpoint_inputs,
                            runtime_metadata, file_sha256)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['coco', 'voc'], required=True)
    ap.add_argument('--backbone', choices=['openai', 'laion'], default='openai')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--checkpoint', required=True, type=Path)
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION)
    ap.add_argument('--bootstrap-draws', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261006)
    ap.add_argument('--check-inputs', action='store_true', help='validate prerequisites without running inference')
    ap.add_argument('--tag', choices=['scratch', 'berttiny'], default='scratch',
                     help='display/output tag; --checkpoint selects the actual model')
    args = ap.parse_args()
    ds = args.dataset
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if args.backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    require_inputs({**checkpoint_inputs('NegSplit', args.checkpoint),
                    'external presence pairs': src / 'external_scores.csv',
                    'global references': args.global_calibration,
                    'localized references': b.ISSUE / f'outputs/research_next/{args.backbone}/grounded_reference/calibrators.json',
                    'image path manifest': b.ISSUE / f'outputs/localized_reflection/{args.backbone}/{ds}_evidence.pt',
                    'MCQ rows': b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt',
                    **{f'fold {fold}': b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json'
                       for fold in range(5)}})
    if args.bootstrap_draws < 1:
        raise SystemExit('--bootstrap-draws must be positive')
    if args.check_inputs:
        print('Prerequisites checked; no inference executed. Image paths inside manifests must remain accessible.')
        return
    smoke_checks()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but unavailable')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out_dir) if args.out_dir else b.ISSUE / f'outputs/item1_crop_ablation/{args.backbone}/{ds}_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'COMPLETE').unlink(missing_ok=True)

    model, prep, tok = load(args.backbone)
    for p in model.parameters():
        p.requires_grad_(False)
    concepts = concept_features(b.NAMES, model, tok, args.device)

    print('Fitting external CC3M calibration...', flush=True)
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if args.backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    extframe = pd.read_csv(src / 'external_scores.csv')
    extpaths = sorted(extframe.image_path.unique())
    ext = extract(extpaths, model, prep, args.backbone, 'external', args.workers)
    fits, _ = external(args.backbone, ext, concepts, model, tok)
    del ext
    # NAES's boundary is calibrated on the crop-grounded native representation (same fix as
    # grounded_review_controls.py -- the generic 'global_flip' fit does not match the scale
    # of grounded_vectors()'s output and gave a 7-17pt error on standalone NAES, verified
    # against the cached official standalone score tensor reproducing Table 7's 70.30/80.99).
    # Hybrid phrase evidence uses original-image vectors and a separate global reference.
    grounded_ref = json.loads((b.ISSUE / f'outputs/research_next/{args.backbone}/grounded_reference/calibrators.json').read_text())
    reference = grounded_ref['crops']
    boundary = reference['threshold']
    hybrid_boundary = global_reference(args.backbone, args.global_calibration)

    print(f'Extracting 14-crop features for {ds}...', flush=True)
    oldbank = torch.load(b.ISSUE / f'outputs/localized_reflection/{args.backbone}/{ds}_evidence.pt',
                          weights_only=False, map_location='cpu')
    features = extract(oldbank['paths'], model, prep, args.backbone, ds, args.workers)
    paths = features['paths']
    lookup = {p: i for i, p in enumerate(paths)}
    raw, locations, neighbors = evidence(features, concepts.numpy())
    flip = features['flip']

    original = torch.load(b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)['rows']
    captions = [r['caption'] for r in original]
    ns, nt = load_negsplit(str(args.checkpoint), device=args.device)
    parsed = parse_captions(captions, ns, nt, device=args.device)
    del ns, nt
    rows = [dict(r, negsplit=p, caption_type=ROUTE[p['route']]) for r, p in zip(original, parsed)]
    kinds, pos, neg = metadata(rows)
    n = len(rows) // 4
    gt = np.array([r['correct_answer'] for r in rows[::4]])
    types = np.array([r['correct_answer_template'] for r in rows[::4]])
    images_per_question = np.array([r['image_path'] for r in rows[::4]])

    root = str(pcf.NEAT / 'raw_data/images/val2017') if ds == 'coco' else str(pcf.NEAT)
    qi = np.array([lookup[str(Path(resolve(r['image_path'], root)).resolve())] for r in rows[::4]])
    flatqi = np.repeat(qi, 4)
    scale = float(model.logit_scale.exp())

    # Row A / B text: the FULL caption, 2-view template fusion (matches the pipeline's own
    # template convention so A vs. B isolates crop-grounding alone, nothing else).
    full_tf = encode(texts_for([dict(r, caption_type='positive_only') for r in rows], 2, 'positive'),
                      model, tok, args.device).reshape(n * 4, 2, -1)
    # Row C/D/E text: the affirmative remainder (NegSplit), 2-view template fusion.
    remainder_tf = encode(texts_for(rows, 2, 'positive'), model, tok, args.device).reshape(n * 4, 2, -1)

    def native_from(tf_, relevance):
        return (tf_ * relevance[:, None]).sum(-1).reshape(n, 4, 2).permute(0, 2, 1).numpy()

    # Row A: global image vector (features['flip']), full caption.
    relevance_global = flip[flatqi]
    views_A = native_from(full_tf, relevance_global)

    # Row B: crop-grounded vector driven by LEXICAL mentions in the full caption (no NegSplit).
    pp_lexical = [b.categories(r['caption']) for r in rows]
    relevance_B = grounded_vectors(features, flatqi, pp_lexical, concepts, scale, 'crops', args.device)
    views_B = native_from(full_tf, relevance_B)

    # Row C: crop-grounded vector driven by NegSplit's affirmed category, affirmative remainder text.
    pp_negsplit = [p for group in pos for p in group]
    relevance_CDE = grounded_vectors(features, flatqi, pp_negsplit, concepts, scale, 'crops', args.device)
    views_C = native_from(remainder_tf, relevance_CDE)

    evidence_concept = calibrated_evidence(raw['crop_centered'][qi], fits['crop_centered'], reference)

    # Fixed lambda=0.3 hybrid correction, applied identically to C/D/E (not A/B, which have
    # no decomposition and therefore no hybrid route to correct).
    kfold = b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5'
    fold_ids = np.full(n, -1, dtype=int)
    seen = np.zeros(n, dtype=int)
    for fold in range(5):
        val_idx = np.array(json.loads((kfold / f'fold{fold}.json').read_text())['val_row_idx'])
        fold_ids[val_idx] = fold
        seen[val_idx] += 1
        if set(images_per_question[val_idx]) & set(images_per_question[np.setdiff1d(np.arange(n), val_idx)]):
            raise ValueError(f'{ds}: image leakage across fold {fold}')
    if not np.all(seen == 1):
        raise ValueError('Fold files must cover every question exactly once')
    phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
    unique_phrases = sorted({ph for ph in phrases if ph})
    pidx = {ph: i for i, ph in enumerate(unique_phrases)}
    denied_concepts = encode([f'a photo of a {ph}' for ph in unique_phrases], model, tok, args.device) if unique_phrases else None

    def build_e_arr():
        e_arr = np.full((n, 4), np.nan)
        if not unique_phrases:
            return e_arr
        sims = (features['original'][qi].float() @ denied_concepts.T).numpy()
        for i, ph in enumerate(phrases):
            if ph:
                e_arr[i // 4, i % 4] = sims[i // 4, pidx[ph]]
        return e_arr

    e_arr = build_e_arr()

    def with_hybrid_correction(base_scores, mode):
        return fixed_mcq_correction(base_scores, views_C, e_arr, fold_ids, hybrid_boundary)[0]

    # All corrected rows share training-only moments from the same crop-native scores.
    views_D = with_hybrid_correction(score(views_C, kinds, pos, neg, evidence_concept, boundary, 'standalone'), 'standalone')
    # Pool-centered control (Table 7's middle column): same standalone min-over-denied
    # reflection as D, but centered at the question's own pool mean instead of the fixed
    # external boundary -- isolates whether a better center alone explains candidate-
    # conditioning's gain, or whether the richer candidate-conditioned mapping is needed.
    views_E_pre_correction = score(views_C, kinds, pos, neg, evidence_concept, boundary, 'current')
    step2_base = np.array(views_E_pre_correction, copy=True)
    for q in range(n):
        h = pool_center(kinds[q], pos[q], neg[q], evidence_concept[q])
        if h is None:
            continue
        for j in range(4):
            if kinds[q, j] != 'pure_negative':
                continue
            denied = tuple(dict.fromkeys(neg[q][j]))
            if not denied or not np.isfinite(evidence_concept[q, list(denied)]).all():
                continue
            step2_base[q, :, j] = h + min(h - float(evidence_concept[q, k]) for k in denied)
    views_pool_centered = with_hybrid_correction(step2_base, 'pool')
    # Row E: candidate-conditioned NAES + lambda=0.3 (the full method).
    views_E = with_hybrid_correction(views_E_pre_correction, 'pool')
    # C itself gets no NAES. It sits on the path to E, so its hybrid correction (which only
    # touches hybrid-route candidates regardless of negation-only routing) uses the 'pool'
    # calibration for consistency with E, not because NAES has run yet.
    views_C_corrected = with_hybrid_correction(views_C, 'pool')

    rows_ladder = [('A_global_full_caption_native', views_A),
                   ('B_crop_grounded_full_caption_native', views_B),
                   ('C0_crop_grounded_remainder_native_no_hybrid_correction', views_C),
                   ('C_crop_grounded_remainder_native_plus_hybrid_correction', views_C_corrected),
                   ('D_crop_grounded_remainder_independent_naes', views_D),
                   ('D2_crop_grounded_remainder_pool_centered_reflection', views_pool_centered),
                   ('E_crop_grounded_remainder_conditioned_naes', views_E)]

    results = []
    per_question_avg = {}
    for name, views in rows_ladder:
        rec, avg = om_metrics(views, gt, types)
        per_question_avg[name] = avg
        results.append(dict(backbone=args.backbone, checkpoint=args.tag, dataset=ds, row=name, **rec))
        print(ds, name, 'uniform', round(rec['uniform'], 2), 'pos', round(rec['positive'], 2),
              'hyb', round(rec['hybrid'], 2), 'neg', round(rec['negative'], 2), flush=True)
    pd.DataFrame(results).to_csv(out / 'ladder.csv', index=False)

    ci_rows = []
    names = [r for r, _ in rows_ladder]
    type_masks = {'overall': np.ones(n, bool), 'positive': types == 'positive',
                  'hybrid': types == 'hybrid', 'negative': types == 'negative'}
    for a, b_name in zip(names, names[1:]):
        delta_full = per_question_avg[b_name] - per_question_avg[a]
        for typ, mask in type_masks.items():
            delta = delta_full[mask]
            lo, hi = paired_cluster_interval(delta, images_per_question[mask], args.bootstrap_draws, args.seed)
            ci_rows.append(dict(dataset=ds, comparison=f'{a} -> {b_name}', type=typ, n=int(mask.sum()),
                                 delta_pp=100 * delta.mean(), ci_low=lo, ci_high=hi))
            if typ == 'overall':
                print(ds, f'{a} -> {b_name}', 'delta', round(100 * delta.mean(), 2),
                      'CI', (round(lo, 2), round(hi, 2)), flush=True)
    pd.DataFrame(ci_rows).to_csv(out / 'adjacent_deltas.csv', index=False)
    np.savez_compressed(out / 'per_question.npz', gt=gt, types=types, groups=images_per_question,
                        folds=fold_ids, **per_question_avg)
    _, gates = fixed_mcq_correction(views_C, views_C, e_arr, fold_ids, hybrid_boundary)
    pd.DataFrame(gates).to_csv(out / 'gate_moments.csv', index=False)
    (out / 'protocol.json').write_text(json.dumps(dict(
        backbone=args.backbone, environment=runtime_metadata(args.checkpoint),
        lambda_fixed=0.3, global_boundary=hybrid_boundary, localized_boundary=boundary,
        calibration_sha256=file_sha256(args.global_calibration), bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=args.seed, bootstrap_cluster='source image', permutations=24,
        hybrid_evidence_image='original', row_A_image='original-plus-flip normalized ensemble',
        gate='current-backbone/checkpoint eligible training-fold crop-native scores; population SD',
        rows=[name for name, _ in rows_ladder]), indent=2))

    (out / 'COMPLETE').write_text('Item 1 crop-grounding ablation ladder complete.\n')


if __name__ == '__main__':
    main()
