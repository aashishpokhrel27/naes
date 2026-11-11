"""From-scratch current signed-correction retrieval across CLIP variants.

Builds fresh global image/video galleries and fresh text features. Reports
original-caption CLIP R@1/R@5, plain single-caption CLIP R-Neg@1/5/10 on the
benchmark's COCO.csv or MSRvtt.csv captions, and the current correction R-Neg.
The backbone-specific global boundary comes from variant_current_mcq.py's
external CC3M calibration stage; retrieval labels do not fit parameters.
"""
import argparse, ast, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_step1_eval as b
import grounded_retrieval as g
from mcq_held_out_minimal import _wrap, encode_texts
from presence_calibration_factorial import NEAT
from retrieval_mqrr_cv_backbone import dense
from msrvtt_clip_baseline import extract_frames, resolve_video
sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions
from multi_backbone import load_variant
from paper_protocol import require_inputs, checkpoint_inputs, runtime_metadata, file_sha256

OUT = b.ISSUE / 'outputs/variant_current'


def gallery_features(paths, model, preprocess, dataset, device, batch_size=32):
    """Encode a fresh global gallery; four-frame mean for MSR-VTT."""
    features = []
    is_video = dataset == 'msrvtt'
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images, counts = [], []
            for path in batch:
                if is_video:
                    frames, failed = extract_frames(path, 4)
                    if failed or len(frames) != 4:
                        raise RuntimeError(f'Could not decode four frames from {path}')
                    counts.append(4)
                    images.extend(preprocess(im.convert('RGB')) for im in frames)
                else:
                    with Image.open(path) as im: images.append(preprocess(im.convert('RGB')))
            z = model.encode_image(torch.stack(images).to(device)).float()
            if is_video:
                z = F.normalize(z.reshape(len(batch), 4, -1).mean(1), dim=-1)
            else:
                z = F.normalize(z, dim=-1)
            features.append(z.cpu())
            done = min(start + len(batch), len(paths))
            if done % 500 == 0 or done == len(paths):
                print(dataset, 'gallery features', done, '/', len(paths), flush=True)
    return torch.cat(features)


def enc(texts, model, tokenizer, device, batch=256):
    out = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            tokens = tokenizer(texts[start:start + batch], context_length=model.context_length).to(device)
            out.append(F.normalize(model.encode_text(tokens).float(), dim=-1).cpu())
    return torch.cat(out)


def ranks_and_recall(scores, targets):
    # Matches the paper's stable ordinal-rank convention.
    ranks = dense(scores)
    target_rank = ranks.gather(1, targets[:, None])
    value = (ranks < target_rank).sum(1) + 1
    return {f'RNeg@{k}': float((value <= k).float().mean().item() * 100) for k in (1, 5, 10)}


def original_caption_recall(captions, targets_np, gallery, model, tokenizer, device, batch_size=64):
    """Plain CLIP R retrieval on the aligned -original.csv captions (single view)."""
    text = enc(captions, model, tokenizer, device)
    gallery = gallery.to(device)
    targets = torch.as_tensor(targets_np, device=device, dtype=torch.long)
    ranks = []
    with torch.inference_mode():
        for start in range(0, len(captions), batch_size):
            end = min(start + batch_size, len(captions))
            sim = text[start:end].to(device) @ gallery.T
            order = dense(sim)
            target_rank = order.gather(1, targets[start:end, None])
            ranks.extend(((order < target_rank).sum(1) + 1).cpu().tolist())
    ranks = torch.as_tensor(ranks)
    return {f'R@{k}': float((ranks <= k).float().mean() * 100) for k in (1, 5)}


def get_fold_ids(dataset, targets, gallery_n, n):
    rng = np.random.default_rng(0)
    if dataset == 'coco': return (rng.permutation(gallery_n) % 5)[targets]
    # Preserve the main retrieval protocol's RNG sequence for MSR-VTT-only runs.
    rng.permutation(len(pd.read_csv(b.ROOT / 'retrieval/COCO.csv')))
    return rng.permutation(n) % 5


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', required=True, choices=['vitl14', 'vitl14_openai', 'vitl14_laion2b', 'vith14_laion2b', 'siglip', 'siglip_vitb16', 'siglip2', 'siglip2_vitb32', 'siglip2_vitl16'])
    ap.add_argument('--datasets', default='coco,msrvtt')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--output-root', type=Path, default=b.ROOT / 'outputs/reproduction/backbone_transfer')
    ap.add_argument('--check-inputs', action='store_true')
    args = ap.parse_args()
    OUT = args.output_root
    datasets = [ds.strip().lower() for ds in args.datasets.split(',') if ds.strip()]
    if not datasets or set(datasets) - {'coco', 'msrvtt'} or args.batch_size < 1:
        raise SystemExit('Choose datasets coco and/or msrvtt and a positive batch size')
    required = {**checkpoint_inputs('NegSplit', args.checkpoint),
                'COCO fold population': b.ROOT / 'retrieval/COCO.csv'}
    for ds in datasets:
        stem = 'COCO' if ds == 'coco' else 'MSRvtt'
        required[f'{ds} captions'] = b.ROOT / f'retrieval/{stem}.csv'
        required[f'{ds} original captions'] = b.ROOT / f'retrieval/{stem}-original.csv'
        required[f'{ds} gallery root'] = NEAT / ('raw_data/images/val2017' if ds == 'coco' else 'raw_data/videos/TestVideo')
    require_inputs(required)
    cal_path = OUT / args.variant / 'calibration.json'
    if args.check_inputs:
        print(f'Calibration dependency: {cal_path} (created by transfer MCQ if not yet present).')
        print('Transfer retrieval input checks passed; no models loaded.')
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use srun on an allocated GPU.')
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not cal_path.exists():
        raise FileNotFoundError(f'Run backbone_transfer_mcq.py first with the same --variant/--output-root: {cal_path}')
    calibration = json.loads(cal_path.read_text())
    if calibration.get('variant') != args.variant:
        raise ValueError('Calibration variant does not match; regenerate using transfer MCQ')
    c = float(calibration['global_clip']['threshold'])
    model, preprocess, tokenizer, model_name, pretrained = load_variant(args.variant, args.device)
    parser, parser_tok = load_negsplit(args.checkpoint, device=args.device)
    result_rows = []
    out = OUT / args.variant
    (out / 'RETRIEVAL_COMPLETE').unlink(missing_ok=True)
    (out / 'retrieval_protocol.json').write_text(json.dumps(dict(
        variant=args.variant, model=model_name, pretrained=pretrained,
        environment=runtime_metadata(args.checkpoint), calibration_sha256=file_sha256(cal_path),
        global_boundary=c, lambda_fixed=.3, topk=50, fold_seed=0,
        video_pooling='mean raw frame features then normalize; four uniformly sampled frames',
        gallery_batch_size=args.batch_size, precision='float32; TF32 disabled'), indent=2))
    cache_dir = OUT / args.variant / 'retrieval_features'
    cache_dir.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        ds = ds.strip().lower()
        if ds not in ('coco', 'msrvtt'): raise ValueError(f'Unsupported retrieval dataset: {ds}')
        captions, targets_np, _, ids, paths = g.paired_data(ds)
        n = len(targets_np); gallery_n = len(ids)
        gallery_path = cache_dir / f'{ds}_gallery.pt'
        fingerprint = dict(variant=args.variant, model=model_name, pretrained=pretrained,
                          dataset=ds, paths=paths, frame_count=4 if ds == 'msrvtt' else 1,
                          version='raw_frame_mean_then_normalize_fp32')
        if gallery_path.exists():
            saved = torch.load(gallery_path, map_location='cpu', weights_only=False)
            if saved.get('fingerprint') != fingerprint:
                raise RuntimeError(f'Gallery cache provenance mismatch: {gallery_path}')
            gallery = saved['features'].float()
        else:
            gallery = gallery_features(paths, model, preprocess, ds, args.device, args.batch_size)
            torch.save(dict(fingerprint=fingerprint, features=gallery), gallery_path)

        neg_caps = captions['R-Neg']
        original_r = original_caption_recall(captions['R'], targets_np, gallery,
                                             model, tokenizer, args.device)
        parsed = parse_captions(neg_caps, parser, parser_tok, device=args.device)
        affirmed = [p['affirmed'] if p['route'] == 'hybrid' else cap
                    for p, cap in zip(parsed, neg_caps)]
        phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
        eligible = np.asarray([bool(x) for x in phrases])
        if not eligible.any(): raise RuntimeError(f'{ds}: parser resolved no hybrid denials')
        unique_phrases = list(dict.fromkeys(x for x in phrases if x))
        phrase_lookup = {p: i for i, p in enumerate(unique_phrases)}
        # Plain CLIP R-Neg baseline: score each benchmark negated caption exactly
        # as written in COCO.csv / MSRvtt.csv, with one text embedding and no
        # decomposition, prompt ensemble, or correction.
        raw_neg_text = enc([x or '.' for x in neg_caps], model, tokenizer, args.device)
        affirmed_views = torch.stack([enc([_wrap(x, t) or '.' for x in affirmed], model, tokenizer, args.device)
                                      for t in ('{}', 'a photo of {}')], dim=1)
        denied = enc(['a photo of a ' + p for p in unique_phrases], model, tokenizer, args.device).to(args.device)
        gallery = gallery.float()
        targets = torch.as_tensor(targets_np, device=args.device, dtype=torch.long)
        folds = get_fold_ids(ds, targets_np, gallery_n, n)

        # First pass estimates the label-free per-view gate moments from training
        # folds' top-50 affirmative hybrid scores, matching the current protocol.
        top_ids = torch.empty((n, min(50, gallery_n)), dtype=torch.long)
        top_scores = torch.empty((n, 2, min(50, gallery_n)), dtype=torch.float32)
        for start in range(0, n, 64):
            end = min(start + 64, n)
            sim = torch.einsum('qvd,gd->qvg', affirmed_views[start:end].to(args.device), gallery.to(args.device))
            idx = sim.mean(1).topk(min(50, gallery_n), dim=-1).indices
            top_ids[start:end] = idx.cpu()
            top_scores[start:end] = sim.gather(2, idx[:, None].expand(-1, 2, -1)).cpu()
        gate = []
        gate_records = []
        for fold in range(5):
            train = (folds != fold) & eligible
            vals = top_scores[train]
            if vals.numel() == 0: raise RuntimeError(f'{ds} fold {fold}: no training hybrid queries')
            mu = vals.mean((0, 2)); sd = vals.std((0, 2), unbiased=True).clamp_min(1e-6)
            gate.append((mu.to(args.device), sd.to(args.device)))
            gate_records.append(dict(fold=fold, mu0=float(mu[0]), mu1=float(mu[1]),
                                     sd0=float(sd[0]), sd1=float(sd[1]), lambda_fixed=.3))
        pd.DataFrame(gate_records).to_csv(out / f'{ds}_retrieval_gate_moments.csv', index=False)

        raw_target_ranks = []; corrected_target_ranks = []
        for start in range(0, n, 64):
            end = min(start + 64, n)
            gal = gallery.to(args.device)
            raw_sim = raw_neg_text[start:end].to(args.device) @ gal.T
            aff_sim = torch.einsum('qvd,gd->qvg', affirmed_views[start:end].to(args.device), gal)
            idx = top_ids[start:end].to(args.device)
            qids = torch.arange(start, end, device=args.device)
            valid = torch.as_tensor(eligible[start:end], device=args.device)
            if valid.any():
                qv = qids[valid]
                pids = torch.as_tensor([phrase_lookup[phrases[i]] for i in qv.cpu().tolist()], device=args.device)
                idxv = idx[valid]
                local_gallery = gal[idxv]
                e = (local_gallery * denied[pids, None, :]).sum(-1)
                corrected = aff_sim[valid].clone()
                for fold in range(5):
                    mask = torch.as_tensor(folds[qv.cpu().numpy()] == fold, device=args.device)
                    if not mask.any(): continue
                    mu, sd = gate[fold]
                    # Gather the top-50 affirmative values in the same shortlist order.
                    short_idx = idxv[mask, None, :].expand(-1, 2, -1)
                    short = aff_sim[valid][mask].gather(2, short_idx)
                    z = torch.sigmoid((short - mu[None, :, None]) / sd[None, :, None])
                    changed = short + .3 * (c - e[mask])[:, None, :] * z
                    corrected[mask] = corrected[mask].scatter(2, short_idx, changed)
                aff_sim[valid] = corrected
            method_r = (dense(aff_sim[:, 0]) + dense(aff_sim[:, 1])) / 2
            tt = targets[start:end]
            raw_r = dense(raw_sim)
            raw_target_ranks.extend(((raw_r < raw_r.gather(1, tt[:, None])).sum(1) + 1).cpu().tolist())
            corrected_target_ranks.extend(((method_r < method_r.gather(1, tt[:, None])).sum(1) + 1).cpu().tolist())

        raw_rank = torch.as_tensor(raw_target_ranks)
        method_rank = torch.as_tensor(corrected_target_ranks)
        np.savez_compressed(out / f'{ds}_retrieval_ranks.npz', targets=targets_np, folds=folds,
                            native=raw_rank.numpy(), corrected=method_rank.numpy())
        # Keep the standard original-caption R and negated-caption R-Neg
        # columns side by side. R is method-independent, so it is repeated for
        # both rows; this avoids misleading NaN placeholders in the result CSV.
        for method, ranks in [('plain_clip', raw_rank), ('current_correction', method_rank)]:
            row = dict(variant=args.variant, model=model_name, pretrained=pretrained,
                       dataset=ds, method=method, n=n, gallery=gallery_n, **original_r)
            for k in (1, 5, 10):
                row[f'RNeg@{k}'] = float((ranks <= k).float().mean() * 100)
            result_rows.append(row)
        print(ds, 'R/R-Neg:', result_rows[-2], result_rows[-1], flush=True)
        pd.DataFrame(result_rows).to_csv(out / 'retrieval_neg_accuracy.csv', index=False)

    out = OUT / args.variant
    pd.DataFrame(result_rows).to_csv(out / 'retrieval_neg_accuracy.csv', index=False)
    (out / 'RETRIEVAL_COMPLETE').write_text('Fresh variant galleries and current-correction retrieval evaluation complete.\n')
    print(pd.DataFrame(result_rows).to_string(index=False), flush=True)


if __name__ == '__main__': main()
