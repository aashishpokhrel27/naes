"""Fresh batch-one latency benchmark for MCQ and retrieval (paper_7.tex tab:latency).

Reproduces the METHODOLOGY of the paper's Table (tab:latency): batch-one
timings for plain CLIP vs. the current method (NAES + fixed
lambda=0.3), on OpenAI CLIP ViT-B/32 QuickGELU in float32, with one
warm-up repetition per item and `--repeats` timed repetitions, reporting
median and 90th-percentile (P90) millisecond latency over all timed
observations.

IMPORTANT — hardware dependence: the paper's numbers were measured on one
NVIDIA RTX A6000. Millisecond values measured here will differ on any other
GPU/driver/CUDA version/batch-size, and will differ run-to-run even on
identical hardware. This script measures the stated workload and reports
both absolute times and within-run slowdown ratios. Neither must match the
manuscript or remain constant across machines.

MCQ timing (per question, matches the paper's definition): fresh crop+flip
image encoding (14 crops, CLIP ViT-B/32), fresh NegSplit parsing of the four
options, fresh positive-view text encoding, fresh denied-object phrase
encoding, crop-grounded NAES scoring, and the fixed lambda=0.3 correction
and rank decision. Disk image decode is excluded (timed loop reuses a
decoded PIL image), matching the paper's stated exclusions.

Retrieval timing (per query): the paper's cached image/video gallery is
reused (gallery construction is excluded, as in the paper), but query text
decomposition (NegSplit), two-view text encoding, denied-phrase encoding,
top-50 shortlist correction, and full-gallery two-view ordinal rank fusion
are all freshly computed per query. Fold-level unlabeled gate moments
(mu/sd) are fit once from training folds before timing starts -- this is
setup cost, same as the paper's own exclusion of "gallery construction".

Calibration (the external CC3M presence boundary and the grounded-reference
threshold used by NAES scoring) is fit once before timing starts, using the
same external-calibration machinery as compute_fresh_tables.py (not copied
from any cached MCQ/retrieval "expected" result) -- this is model setup
cost and is excluded from the timed region, exactly like model
initialization is excluded in the paper's own protocol.

Usage:
  python latency_benchmark.py --checkpoint ../../../negsplit/checkpoints/negsplit-scratch \
      --mcq-reference-dir /path/to/mcq_ablation/openai/scratch \
      --backbone openai --device cuda --n 200 --repeats 3 \
      --out-dir outputs/latency_benchmark
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from naes_review_controls import encode, metadata, score as naes_score
from research_next import external, calibrated_evidence
from research_next_features import extract, grounded_vectors
from mcq_hybrid_pool_backbones import ROUTE
from ktn_paper_control import concept_features
from laion2b_mcq_hybrid import apply_hybrid
from paper_protocol import (CALIBRATION, global_reference, require_inputs,
                            checkpoint_inputs, runtime_metadata, file_sha256)
from laion2b_mcq_ensemble import texts_for
from localized_reflection import crops
from mcq_held_out_minimal import resolve, _wrap, encode_texts
from retrieval_mqrr_cv_backbone import FOLDS, LAMBDAS, correct, dense, image_gallery, video_gallery

sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions  # noqa: E402
sys.path.insert(0, str(b.ROOT / 'retrieval'))
from msrvtt_clip_baseline import resolve_video  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return (time.perf_counter() - t) * 1000.0, out


def summarize(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), median_ms=float(np.median(x)), p90_ms=float(np.quantile(x, 0.9)), mean_ms=float(x.mean()))


def fit_calibration(backbone, model, prep, tok, device, workers):
    """One-time external CC3M calibration (setup cost, excluded from timing),
    same machinery as compute_fresh_tables.py's mcq_table()."""
    concepts = concept_features(b.NAMES, model, tok, device)
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    extframe = pd.read_csv(src / 'external_scores.csv')
    extpaths = sorted(extframe.image_path.unique())
    ext = extract(extpaths, model, prep, backbone, 'external', workers)
    fits, _ = external(backbone, ext, concepts, model, tok)
    del ext
    grounded_ref = json.loads((b.ISSUE / f'outputs/research_next/{backbone}/grounded_reference/calibrators.json').read_text())['crops']
    return concepts, fits, grounded_ref


def mcq_latency(args, model, prep, tok, ns, nt, concepts, fits, reference):
    records = []
    boundary = reference['threshold']
    hybrid_boundary = global_reference(args.backbone, args.global_calibration)
    concepts_np = concepts.detach().float().cpu().numpy()
    for ds in ('coco', 'voc'):
        rows_cached = torch.load(b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt',
                                  map_location='cpu', weights_only=True)['rows']
        n = len(rows_cached) // 4
        gate_path = args.mcq_reference_dir / ds / 'gate_moments.csv'
        gate_frame = pd.read_csv(gate_path).set_index('fold')
        if set(gate_frame.index) != set(range(5)):
            raise ValueError(f'{ds}: expected exactly five fold gate records')
        gate_parameters = {int(fold): (float(row.mu), float(row.sd)) for fold, row in gate_frame.iterrows()}
        kfold = b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5'
        fold_ids = np.full(n, -1, dtype=int)
        for fold in range(5):
            val_idx = np.array(json.loads((kfold / f'fold{fold}.json').read_text())['val_row_idx'])
            fold_ids[val_idx] = fold
        rng = np.random.default_rng(args.seed + (0 if ds == 'coco' else 1))
        qids = rng.choice(n, min(args.n, n), replace=False)
        root = pcf.NEAT / 'raw_data/images/val2017' if ds == 'coco' else pcf.NEAT
        for q in qids:
            rr = [dict(r) for r in rows_cached[q * 4:q * 4 + 4]]
            path = resolve(rr[0]['image_path'], str(root))
            with Image.open(path) as raw:
                im = raw.convert('RGB')
            for rep in range(args.repeats + 1):
                warm = rep == 0

                def plain_work():
                    pixels = prep(im).unsqueeze(0).to(args.device)
                    prompts = [r['caption'] for r in rr]
                    with torch.inference_mode():
                        iv = F.normalize(model.encode_image(pixels).float(), dim=-1)[0]
                        tv = F.normalize(model.encode_text(tok(prompts).to(args.device)).float(), dim=-1)
                        return int((tv @ iv).argmax())

                plain_elapsed, plain_prediction = timed(plain_work)
                if not warm:
                    records.append(dict(dataset=ds, question=int(q), repeat=rep - 1, method='plain_clip',
                                        prediction=plain_prediction, latency_ms=plain_elapsed))

                def work():
                    parsed = parse_captions([r['caption'] for r in rr], ns, nt, device=args.device, show_progress=False)
                    for r, p in zip(rr, parsed):
                        r['negsplit'] = p
                        r['caption_type'] = ROUTE[p['route']]
                    kinds, pos, neg = metadata(rr)
                    pixels = torch.stack([prep(x) for x in crops(im) + [ImageOps.mirror(im)]]).to(args.device)
                    with torch.inference_mode():
                        vec = F.normalize(model.encode_image(pixels).float(), dim=-1)
                        crop_sim = (vec[:14].half().float().cpu().numpy() @ concepts_np.T)[None]
                        crop_centered = crop_sim - np.median(crop_sim, axis=-1, keepdims=True)
                        raw_crop = crop_centered.max(axis=1)
                        obj = calibrated_evidence(raw_crop, fits['crop_centered'], reference)[0]
                        texts = texts_for(rr, 2, 'positive')
                        tf = F.normalize(model.encode_text(tok(texts).to(args.device)).float(), dim=-1).cpu().reshape(4, 2, -1)
                        pp = [p for group in pos for p in group]
                        feature = dict(crops=vec[:14].half()[None].cpu(), flip=F.normalize(vec[0] + vec[-1], dim=0).cpu()[None])
                        gv = grounded_vectors(feature, np.zeros(4, dtype=int), pp, concepts, float(model.logit_scale.exp()), 'crops', args.device)
                        native = (tf * gv[:, None, :]).sum(-1).permute(1, 0).numpy()[None]
                        base = naes_score(native, kinds, pos, neg, obj[None], boundary, 'current')
                        phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
                        uniq = list(dict.fromkeys(x for x in phrases if x))
                        denied = np.full((1, 4), np.nan)
                        if uniq:
                            df = encode(['a photo of a ' + x for x in uniq], model, tok, args.device).to(args.device)
                            lookup = {x: i for i, x in enumerate(uniq)}
                            for j, phrase in enumerate(phrases):
                                if phrase:
                                    denied[0, j] = float((vec[0] @ df[lookup[phrase]]).item())
                        mu, sd = gate_parameters[int(fold_ids[q])]
                        final = apply_hybrid(base, denied, .3, mu, sd, hybrid_boundary)
                        return int(b.rank_predict(final)[0])

                elapsed, prediction = timed(work)
                if not warm:
                    records.append(dict(dataset=ds, question=int(q), repeat=rep - 1, method='current_pool_fixed03',
                                        prediction=prediction, latency_ms=elapsed))
            if len(records) % 50 == 0:
                print('MCQ latency progress', ds, len(records), flush=True)
    return records


def retrieval_latency(args, model, prep, tok, ns, nt, c, label):
    """Per-query batch-one retrieval latency: plain CLIP vs. the current
    top-50 fixed-lambda=0.3 correction + two-view ordinal rank fusion. The
    gallery is cached (paper excludes gallery construction); everything else
    (NegSplit parsing, text encoding, correction, rank fusion) is timed fresh
    per query, matching the paper's stated retrieval timing scope."""
    records = []
    rng = np.random.default_rng(0)
    cache = b.ISSUE / f'outputs/retrieval_mqrr_cv/cache_{label}'
    cache.mkdir(parents=True, exist_ok=True)

    for ds in ('coco', 'msrvtt'):
        if ds == 'coco':
            neg = pd.read_csv(b.ROOT / 'retrieval/COCO.csv')
            orig = pd.read_csv(b.ROOT / 'retrieval/COCO-original.csv')
            neg_caps = [ast.literal_eval(x) for x in neg.captions]
            orig_caps = [ast.literal_eval(x) for x in orig.captions]
            rows = [(a, o, int(neg.image_id.iloc[i])) for i, (al, ol) in enumerate(zip(neg_caps, orig_caps)) for a, o in zip(al, ol)]
            ids = sorted(neg.image_id.astype(int))
            lookup = {x: i for i, x in enumerate(ids)}
            targets = np.array([lookup[r[2]] for r in rows])
            gallery = image_gallery(ids, model, prep, args.device, cache / 'coco_gallery.pt').to(args.device)
        else:
            neg = pd.read_csv(b.ROOT / 'retrieval/MSRvtt.csv')
            orig = pd.read_csv(b.ROOT / 'retrieval/MSRvtt-original.csv')
            neg_caps_flat = [str(ast.literal_eval(x)[0]) for x in neg.captions]
            orig_caps_flat = [str(ast.literal_eval(x)[0]) for x in orig.captions]
            rows = list(zip(neg_caps_flat, orig_caps_flat, range(len(neg_caps_flat))))
            targets = np.arange(len(rows))
            paths = [resolve_video(str(p), str(pcf.NEAT / 'raw_data/videos/TestVideo')) for p in neg.filepath]
            gallery = video_gallery(paths, model, prep, args.device, cache / 'msrvtt_gallery.pt').to(args.device)

        n = len(rows)
        gallery_n = gallery.shape[0]
        folds = (rng.permutation(gallery_n) % FOLDS)[targets] if ds == 'coco' else rng.permutation(n) % FOLDS

        # One-time (excluded from timing) setup: text decomposition of every
        # query plus fold-level unlabeled gate moments -- same exclusion the
        # paper makes for gallery construction.
        with torch.inference_mode():
            parsed_all = parse_captions([r[0] for r in rows], ns, nt, device=args.device)
        affirmed_all = [p['affirmed'] if p['route'] == 'hybrid' else cap for p, (cap, _, _) in zip(parsed_all, rows)]
        phrase_all = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed_all]
        with torch.inference_mode():
            feats0 = encode_texts([_wrap(a, '{}') for a in affirmed_all], model, tok, args.device, batch_size=128).to(args.device)
            feats1 = encode_texts([_wrap(a, 'a photo of {}') for a in affirmed_all], model, tok, args.device, batch_size=128).to(args.device)
            sim0, sim1 = feats0 @ gallery.T, feats1 @ gallery.T
        eligible = np.asarray([bool(x) for x in phrase_all])
        mu_by_fold, sd_by_fold = {}, {}
        for fold in range(FOLDS):
            train = (folds != fold) & eligible
            if not train.any():
                raise RuntimeError(f'{ds} fold {fold}: no training hybrid queries')
            idx = torch.topk((sim0[train] + sim1[train]) / 2, min(50, gallery_n), dim=1).indices
            a0 = sim0[train].gather(1, idx)
            a1 = sim1[train].gather(1, idx)
            mu_by_fold[fold] = [a0.mean(), a1.mean()]
            sd_by_fold[fold] = [a0.std().clamp_min(1e-6), a1.std().clamp_min(1e-6)]
        del feats0, feats1, sim0, sim1

        q_rng = np.random.default_rng(args.seed + (2 if ds == 'coco' else 3))
        qids = q_rng.choice(n, min(args.n, n), replace=False)
        for q in qids:
            neg_cap, orig_cap, _ = rows[q]
            for rep in range(args.repeats + 1):
                warm = rep == 0

                def plain_work():
                    with torch.inference_mode():
                        ft = F.normalize(model.encode_text(tok([orig_cap]).to(args.device)).float(), dim=-1)
                        return int((ft @ gallery.T).argmax())

                plain_elapsed, plain_prediction = timed(plain_work)
                if not warm:
                    records.append(dict(dataset=ds, query=int(q), repeat=rep - 1, method='plain_clip',
                                        prediction=plain_prediction, target=int(targets[q]), latency_ms=plain_elapsed))

                def work():
                    p = parse_captions([neg_cap], ns, nt, device=args.device, show_progress=False)[0]
                    aff = p['affirmed'] if p['route'] == 'hybrid' else neg_cap
                    phrase = (p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else ''
                    with torch.inference_mode():
                        prompts = [_wrap(aff, '{}'), _wrap(aff, 'a photo of {}')] + (['a photo of a ' + phrase] if phrase else [])
                        tf = F.normalize(model.encode_text(tok(prompts).to(args.device)).float(), dim=-1)
                        v = tf[0:2] @ gallery.T
                        top = v.mean(0).topk(min(50, gallery_n)).indices
                        if phrase:
                            fold = int(folds[q]) if int(folds[q]) in mu_by_fold else next(iter(mu_by_fold))
                            mu, sd = mu_by_fold[fold], sd_by_fold[fold]
                            e = (gallery[top] @ tf[2])
                            short = v[:, top]
                            z = torch.sigmoid((short - torch.stack(mu)[:, None]) / torch.stack(sd)[:, None])
                            corrected = short + 0.3 * (c - e)[None, :] * z
                            full = v.clone()
                            full.scatter_(1, top[None, :].expand(2, -1), corrected)
                        else:
                            full = v
                        ranks = (dense(full[0:1])[0] + dense(full[1:2])[0]) / 2
                        return int(ranks.argmin())

                elapsed, prediction = timed(work)
                if not warm:
                    records.append(dict(dataset=ds, query=int(q), repeat=rep - 1, method='current_top50_fixed03_rank_fusion',
                                        prediction=prediction, target=int(targets[q]), latency_ms=elapsed))
            if len(records) % 100 == 0:
                print('retrieval latency progress', ds, len(records), flush=True)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--backbone', choices=['openai', 'laion'], default='openai')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20261027)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION)
    ap.add_argument('--mcq-reference-dir', type=Path, required=True,
                    help='matching MCQ ablation directory containing coco/voc gate_moments.csv and protocol.json')
    ap.add_argument('--check-inputs', action='store_true')
    args = ap.parse_args()
    if args.n < 1 or args.repeats < 1 or args.workers < 0:
        raise SystemExit('n/repeats must be positive and workers nonnegative')
    required = {**checkpoint_inputs('NegSplit', args.checkpoint), 'global references': args.global_calibration}
    required['COCO gallery root'] = pcf.NEAT / 'raw_data/images/val2017'
    required['video gallery root'] = pcf.NEAT / 'raw_data/videos/TestVideo'
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if args.backbone == 'openai' else 'outputs/laion2b/cc3m_presence_calibration')
    required['external calibration pairs'] = src / 'external_scores.csv'
    required['localized references'] = b.ISSUE / f'outputs/research_next/{args.backbone}/grounded_reference/calibrators.json'
    for ds in ['coco', 'voc']:
        required[f'{ds} gate moments'] = args.mcq_reference_dir / ds / 'gate_moments.csv'
        required[f'{ds} gate provenance'] = args.mcq_reference_dir / ds / 'protocol.json'
        required[f'{ds} MCQ rows'] = b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt'
        for fold in range(5):
            required[f'{ds} fold {fold}'] = b.ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json'
    for stem in ['COCO', 'MSRvtt']:
        for suffix in ['', '-original']:
            required[f'{stem}{suffix} captions'] = b.ROOT / f'retrieval/{stem}{suffix}.csv'
    require_inputs(required)
    checksum = file_sha256(Path(args.checkpoint) / 'negsplit.pt')
    for ds in ['coco', 'voc']:
        metadata = json.loads((args.mcq_reference_dir / ds / 'protocol.json').read_text())
        if metadata['backbone'] != args.backbone or metadata['environment']['checkpoint_sha256']['negsplit.pt'] != checksum:
            raise SystemExit(f'{ds}: gate provenance does not match this backbone/checkpoint')
        if abs(float(metadata['global_boundary']) - global_reference(args.backbone, args.global_calibration)) > 1e-12:
            raise SystemExit(f'{ds}: gate run used a different global reference')
    if args.check_inputs:
        print('Latency input/provenance checks passed; no timed experiment executed.')
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is required for a meaningful GPU latency benchmark.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.backbone == 'openai':
        from quickgelu_model import clip_model
        model, prep, tok = clip_model(args.device)
    else:
        import laion2b_backbone as lb
        model, prep, tok = lb.clip_model(args.device)

    ns, nt = load_negsplit(args.checkpoint, device=args.device)
    print('Fitting external calibration (one-time setup, excluded from timing)...', flush=True)
    concepts, fits, reference = fit_calibration(args.backbone, model, prep, tok, args.device, args.workers)

    gpu_name = torch.cuda.get_device_name(0)
    out = Path(args.out_dir) if args.out_dir else b.ROOT / 'outputs/reproduction/latency'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'COMPLETE').unlink(missing_ok=True)
    mcq_records = mcq_latency(args, model, prep, tok, ns, nt, concepts, fits, reference)
    pd.DataFrame(mcq_records).to_csv(out / 'per_request_mcq.csv', index=False)
    c = global_reference(args.backbone, args.global_calibration)
    retrieval_records = retrieval_latency(args, model, prep, tok, ns, nt, c, args.backbone)

    d = pd.DataFrame(mcq_records)
    d.to_csv(out / 'per_request_mcq.csv', index=False)
    r = pd.DataFrame(retrieval_records)
    r.to_csv(out / 'per_request_retrieval.csv', index=False)
    summary = [dict(task='mcq', dataset=ds, method=m, **summarize(g.latency_ms)) for (ds, m), g in d.groupby(['dataset', 'method'])]
    summary += [dict(task='retrieval', dataset=ds, method=m, **summarize(g.latency_ms)) for (ds, m), g in r.groupby(['dataset', 'method'])]
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    (out / 'PROTOCOL.json').write_text(json.dumps(dict(
        gpu=gpu_name, n=args.n, repeats=args.repeats, warmup=1, seed=args.seed,
        precision='float32; TF32 disabled', batch_size=1, backbone=args.backbone,
        environment=runtime_metadata(args.checkpoint), global_boundary=c,
        global_calibration_sha256=file_sha256(args.global_calibration),
        mcq_gate_sources={ds: file_sha256(args.mcq_reference_dir / ds / 'gate_moments.csv') for ds in ['coco', 'voc']},
        excluded='model/calibration setup, disk decode, gallery construction and fold gate preparation',
        baseline_retrieval='original caption encode + global-gallery cosine argmax',
        method_retrieval='negated caption decomposition + two views + top-50 correction + full-gallery rank fusion',
        method_order='plain CLIP then NAES per repetition; one warm-up per request/method',
        caveat='Absolute times and slowdown ratios are measured for this hardware/software/workload; no manuscript match is required.',
    ), indent=2) + '\n')
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    ratios = []
    for task in ['mcq', 'retrieval']:
        for ds in ['coco', 'voc' if task == 'mcq' else 'msrvtt']:
            rows = [row for row in summary if row['task'] == task and row['dataset'] == ds]
            plain = next(row for row in rows if row['method'] == 'plain_clip')
            full = next(row for row in rows if row['method'] != 'plain_clip')
            ratios.append(dict(task=task, dataset=ds, median_slowdown=full['median_ms'] / plain['median_ms']))
    pd.DataFrame(ratios).to_csv(out / 'slowdown_ratios.csv', index=False)
    print(pd.DataFrame(ratios).to_string(index=False), flush=True)
    (out / 'COMPLETE').write_text('Hardware-specific MCQ/retrieval latency measurement completed.\n')


if __name__ == '__main__':
    main()
