"""Fresh retrieval ablation: raw/affirmed text, one/two views, fixed correction.

Uses the same checkpoint, galleries, external references and fixed lambda=0.3
scoring implementation as retrieval_r5_and_rneg5.py. No historical parses,
text embeddings or expected-result assertions are needed. Both datasets are
evaluated by default; source-cluster bootstrap intervals use 10,000 draws.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
from presence_calibration_factorial import NEAT
from paper_protocol import (CALIBRATION, global_reference, checkpoint_inputs,
                            require_inputs, runtime_metadata, file_sha256,
                            paired_cluster_interval)


def rank_value(ranks, targets):
    return ((ranks < ranks.gather(1, targets[:, None])).sum(1) + 1).cpu().numpy()


def text_view_ranks(captions, gallery, model, tok, device, targets):
    from mcq_held_out_minimal import _wrap, encode_texts
    from retrieval_mqrr_cv_backbone import dense

    with torch.inference_mode():
        scores = []
        for template in ['{}', 'a photo of {}']:
            feats = encode_texts([_wrap(text, template) for text in captions], model, tok,
                                 device, batch_size=128).to(device)
            scores.append(feats @ gallery.T)
        first = dense(scores[0])
        return rank_value(first, targets), rank_value((first + dense(scores[1])) / 2, targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--backbone', choices=['openai', 'laion'], default='openai')
    ap.add_argument('--datasets', default='coco,msrvtt')
    ap.add_argument('--device', choices=['cuda'], default='cuda')
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--bootstrap-draws', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261006, help='bootstrap seed; fold seed stays 0')
    ap.add_argument('--check-inputs', action='store_true', help='check prerequisites without loading models')
    args = ap.parse_args()
    datasets = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if not datasets or set(datasets) - {'coco', 'msrvtt'} or args.bootstrap_draws < 1:
        raise SystemExit('Use datasets coco and/or msrvtt and positive bootstrap draws')
    required = {**checkpoint_inputs('NegSplit', args.checkpoint),
                'global references': args.global_calibration,
                'COCO fold population': b.ROOT / 'retrieval/COCO.csv'}
    for ds in datasets:
        stem = 'COCO' if ds == 'coco' else 'MSRvtt'
        required[f'{ds} original captions'] = b.ROOT / f'retrieval/{stem}-original.csv'
        required[f'{ds} negated captions'] = b.ROOT / f'retrieval/{stem}.csv'
        required[f'{ds} raw gallery directory'] = NEAT / (
            'raw_data/images/val2017' if ds == 'coco' else 'raw_data/videos/TestVideo')
    require_inputs(required)
    if args.check_inputs:
        print('Prerequisites checked; no model inference. Individual gallery files are checked during data loading.')
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; run inside a GPU allocation')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from research_next import load
    from grounded_retrieval import paired_data
    from retrieval_r5_and_rneg5 import ranks_for_captions, negated_leak_free
    from retrieval_mqrr_cv_backbone import image_gallery, video_gallery
    from negsplit import load_negsplit, parse_captions

    model, prep, tok = load(args.backbone)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    ns, nt = load_negsplit(str(args.checkpoint), device=args.device)
    out = args.out_dir or b.ROOT / f'outputs/reproduction/supporting/retrieval_ablation/{args.backbone}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'COMPLETE').unlink(missing_ok=True)
    boundary = global_reference(args.backbone, args.global_calibration)
    (out / 'protocol.json').write_text(json.dumps(dict(
        backbone=args.backbone, lambda_fixed=0.3, global_boundary=boundary,
        environment=runtime_metadata(args.checkpoint), datasets=datasets,
        calibration_sha256=file_sha256(args.global_calibration),
        fold_seed=0, bootstrap_seed=args.seed, bootstrap_draws=args.bootstrap_draws,
        bootstrap_clusters='source image/video', text_batch_size=128,
        original_text_batch_size=256, topk=50, gate='shared main retrieval fixed-weight implementation',
        history='no historical parsed captions, text features or expected-result arrays'), indent=2))
    cache = b.ISSUE / f'outputs/retrieval_mqrr_cv/cache_{args.backbone}'
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    coco_folds = rng.permutation(len(pd.read_csv(b.ROOT / 'retrieval/COCO.csv'))) % 5
    records, intervals = [], []
    # Fixed iteration order makes dataset selection/order independent of fold assignment.
    for ds in ['coco', 'msrvtt']:
        if ds not in datasets:
            continue
        captions, targets, groups, ids, paths = paired_data(ds)
        folds = coco_folds[targets] if ds == 'coco' else rng.permutation(len(targets)) % 5
        print(f'{args.backbone}/{ds}: fresh retrieval ablation, {len(targets)} queries', flush=True)
        gallery = (image_gallery(ids, model, prep, args.device, cache / 'coco_gallery.pt') if ds == 'coco' else
                   video_gallery(paths, model, prep, args.device, cache / 'msrvtt_gallery.pt')).to(args.device)
        with torch.inference_mode():
            parsed = parse_captions(captions['R-Neg'], ns, nt, device=args.device)
        affirmed = [p['affirmed'] if p['route'] == 'hybrid' else text
                    for p, text in zip(parsed, captions['R-Neg'])]
        target_tensor = torch.as_tensor(targets, device=args.device)
        raw_one, raw_two = text_view_ranks(captions['R-Neg'], gallery, model, tok, args.device, target_tensor)
        affirmed_one, affirmed_two = text_view_ranks(affirmed, gallery, model, tok, args.device, target_tensor)
        original = ranks_for_captions(captions['R'], targets, gallery, model, tok, args.device)
        audit = out / ds
        negated_leak_free(ds, captions['R-Neg'], targets, folds, gallery, model, tok,
                          ns, nt, boundary, args.device, audit, parsed=parsed)
        corrected = np.load(audit / 'negated_ranks.npz')
        # This is an internal same-run consistency check, not a historical-result assertion.
        np.testing.assert_array_equal(affirmed_two, corrected['base'])
        methods = {
            'raw_RNeg_one_template': raw_one,
            'raw_RNeg_two_template_rank_fusion': raw_two,
            'affirmed_RNeg_one_template': affirmed_one,
            'affirmed_RNeg_two_template_rank_fusion': affirmed_two,
            'fixed03_RNeg_two_template_rank_fusion': corrected['corrected'],
        }
        for name, ranks in methods.items():
            row = dict(backbone=args.backbone, dataset=ds, method=name,
                       n=len(targets), gallery=len(ids), resolved_hybrids=sum(p['route'] == 'hybrid' and bool(p.get('neg_obj')) for p in parsed))
            for k in [1, 5, 10]:
                row[f'R@{k}'] = 100 * (original <= k).mean()
                row[f'RNeg@{k}'] = 100 * (ranks <= k).mean()
            records.append(row)
        pd.DataFrame(records).to_csv(out / 'results.csv', index=False)
        np.savez_compressed(out / f'{ds}_ranks.npz', targets=targets, groups=groups,
                            folds=folds, R=original, **methods)
        names = list(methods)
        comparisons = list(zip(names, names[1:])) + [(names[0], names[-1])]
        for first, second in comparisons:
            for k in [1, 5, 10]:
                delta = (methods[second] <= k).astype(float) - (methods[first] <= k)
                lo, hi = paired_cluster_interval(delta, groups, args.bootstrap_draws, args.seed)
                intervals.append(dict(backbone=args.backbone, dataset=ds, before=first, after=second,
                                      metric=f'RNeg@{k}', delta_pp=100 * delta.mean(), ci_low=lo, ci_high=hi,
                                      n_queries=len(delta), n_clusters=len(np.unique(groups))))
        pd.DataFrame(intervals).to_csv(out / 'adjacent_deltas.csv', index=False)
        print(pd.DataFrame([r for r in records if r['dataset'] == ds]).to_string(index=False), flush=True)
        del gallery
    (out / 'COMPLETE').write_text('Fresh retrieval component ablation complete.\n')


if __name__ == '__main__':
    main()
