"""From-scratch current-method MCQ evaluation for ViT-L/14, SigLIP and SigLIP2.

Extracts all CLIP image/text features and fits the global and localized
references from the existing external CC3M calibration manifest. No cached
OpenAI/LAION CLIP scores are read. Reports plain CLIP and current NAES + fixed
lambda=.3 accuracy on COCO-MCQ and VOC2007-MCQ.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from ecpr_review_controls import encode, metadata, score
from laion2b_mcq_ensemble import texts_for
from laion2b_mcq_hybrid import apply_hybrid
from mcq_paper_hybrid_grounded import folds_for
from mcq_held_out_minimal import resolve
from order_neutral_eval import metrics
from localized_reflection import crops
from research_next_features import grounded_vectors
from ktn_paper_control import concept_features
sys.path.insert(0, str(b.ROOT / 'negsplit'))
from negsplit import load_negsplit, parse_captions
from multi_backbone import load_variant
from paper_protocol import (require_inputs, checkpoint_inputs, runtime_metadata,
                            file_sha256, fixed_mcq_correction)

ROOT = b.ROOT
OUT = b.ISSUE / 'outputs/variant_current'
EXTERNAL = b.ISSUE / 'outputs/cc3m_presence_calibration/external_scores.csv'
FEATURE_VERSION = 'generic_openclip_crop14_flip_fp32'
WORKERS = 4
VIEW_BATCH = 32
IMAGE_BATCH = 8


class ImageViews(Dataset):
    def __init__(self, paths, preprocess): self.paths, self.preprocess = paths, preprocess
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as raw:
            im = raw.convert('RGB')
            return torch.stack([self.preprocess(x) for x in crops(im) + [ImageOps.mirror(im)]])


def extract_features(paths, model, preprocess, variant, label, device, batch_size=8):
    paths = [str(Path(p).resolve()) for p in paths]
    dest = OUT / variant / 'features' / f'{label}_features.pt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = __import__('hashlib').sha256(json.dumps(dict(paths=paths, variant=variant,
        version=FEATURE_VERSION)).encode()).hexdigest()
    if dest.exists():
        saved = torch.load(dest, map_location='cpu', weights_only=False)
        if saved.get('fingerprint') != fingerprint:
            raise RuntimeError(f'Feature cache provenance mismatch: {dest}')
        return saved
    loader = DataLoader(ImageViews(paths, preprocess), batch_size=batch_size, num_workers=WORKERS,
                        pin_memory=True)
    original, flip, crop_features = [], [], []
    with torch.inference_mode():
        for pixels in loader:
            n = len(pixels); pixels = pixels.to(device, non_blocking=True)
            whole = F.normalize(model.encode_image(pixels[:, 0]).float(), dim=-1)
            flat = pixels[:, 1:].flatten(0, 1)
            encoded = []
            for start in range(0, len(flat), VIEW_BATCH):
                encoded.append(F.normalize(model.encode_image(flat[start:start+VIEW_BATCH]).float(), dim=-1))
            rest = torch.cat(encoded).reshape(n, 14, -1)
            local = torch.cat([whole[:, None], rest[:, :13]], dim=1)
            original.append(whole.cpu()); flip.append(F.normalize(whole + rest[:, 13], dim=-1).cpu())
            crop_features.append(local.half().cpu())
    saved = dict(paths=paths, original=torch.cat(original), flip=torch.cat(flip),
                 crops=torch.cat(crop_features), fingerprint=fingerprint, version=FEATURE_VERSION)
    torch.save(saved, dest)
    return saved


def localized_evidence(features, concepts, batch_size=128):
    out = []
    for start in range(0, len(features['crops']), batch_size):
        crop = features['crops'][start:start+batch_size].float().numpy()
        sims = crop @ concepts.T
        centered = sims - np.median(sims, axis=-1, keepdims=True)
        out.append(centered.max(axis=1))
    return np.concatenate(out)


def fit(x, y):
    z = pcf.fit_sigmoid(np.asarray(x), np.asarray(y, dtype=float))
    if z['slope'] <= 0:
        raise RuntimeError(f'Nonpositive external calibration slope: {z["slope"]}')
    z['threshold'] = z['mean'] - z['sd'] * z['intercept'] / z['slope']
    return z


def map_evidence(x, source, reference):
    scale = reference['sd'] * source['slope'] / (reference['slope'] * source['sd'])
    return reference['threshold'] + scale * (np.asarray(x) - source['threshold'])


def resolve_rows(rows, ds):
    root = pcf.NEAT / 'raw_data/images/val2017' if ds == 'coco' else pcf.NEAT
    return [str(Path(resolve(r['image_path'], str(root))).resolve()) for r in rows]


def denied_phrase_evidence(images, image_indices, phrases, phrase_features, phrase_id):
    """Each option uses its own image index, not a question index into flat options."""
    if len(phrases) % 4 or len(image_indices) != len(phrases):
        raise ValueError('Expected four aligned options per question')
    evidence = np.full((len(phrases) // 4, 4), np.nan)
    for option, phrase in enumerate(phrases):
        if phrase:
            evidence[option // 4, option % 4] = float(
                images[image_indices[option]] @ phrase_features[phrase_id[phrase]])
    return evidence


def external_calibration(variant, model, prep, concepts, scale, device):
    frame = pd.read_csv(EXTERNAL)
    paths = sorted(frame.image_path.astype(str).unique())
    path_id = {str(Path(p).resolve()): i for i, p in enumerate(paths)}
    object_id = {name: i for i, name in enumerate(b.NAMES)}
    ii = np.asarray([path_id[str(Path(p).resolve())] for p in frame.image_path])
    oo = np.asarray([object_id[o] for o in frame.object])
    cal = frame.split.to_numpy() == 'calibration'
    labels = frame.present.to_numpy(dtype=bool)
    if set(frame.loc[cal, 'image_id']) & set(frame.loc[~cal, 'image_id']):
        raise AssertionError('External calibration/evaluation images overlap')
    dimension = concepts.shape[-1]
    concepts_device = concepts.to(device)
    global_bank = np.empty((len(paths), len(b.NAMES)), dtype=np.float32)
    local_bank = np.empty_like(global_bank)
    grounded_bank = np.empty_like(global_bank)
    loader = DataLoader(ImageViews(paths, prep), batch_size=IMAGE_BATCH, num_workers=WORKERS, pin_memory=True)
    with torch.inference_mode():
        offset = 0
        for pixels in loader:
            count = len(pixels); pixels = pixels.to(device, non_blocking=True)
            whole = F.normalize(model.encode_image(pixels[:, 0]).float(), dim=-1)
            flat = pixels[:, 1:].flatten(0, 1); encoded = []
            for start in range(0, len(flat), VIEW_BATCH):
                encoded.append(F.normalize(model.encode_image(flat[start:start+VIEW_BATCH]).float(), dim=-1))
            local = torch.cat([whole[:, None], torch.cat(encoded).reshape(count, 14, dimension)[:, :13]], dim=1)
            sim = local @ concepts_device.T
            center = sim - sim.median(dim=-1, keepdim=True).values
            # NumPy's median averages the central pair for this even-size vocabulary.
            sorted_sim = sim.sort(dim=-1).values
            center = sim - (sorted_sim[..., 39:40] + sorted_sim[..., 40:41]) / 2
            global_bank[offset:offset+count] = (whole @ concepts_device.T).cpu().numpy()
            local_bank[offset:offset+count] = center.max(dim=1).values.cpu().numpy()
            attn = (scale * sim).softmax(dim=1)
            objects = F.normalize(torch.einsum('npo,npd->nod', attn, local), dim=-1)
            grounded_bank[offset:offset+count] = (objects * concepts_device[None]).sum(-1).cpu().numpy()
            offset += count
            if offset % 1000 == 0 or offset == len(paths):
                print('External calibration features', offset, '/', len(paths), flush=True)

    global_values = global_bank[ii, oo]
    global_fit = fit(global_values[cal], labels[cal])
    local_values = local_bank[ii, oo]
    local_fit = fit(local_values[cal], labels[cal])
    grounded_values = grounded_bank[ii, oo]
    grounded_fit = fit(grounded_values[cal], labels[cal])
    dest = OUT / variant
    dest.mkdir(parents=True, exist_ok=True)
    calibration = dict(variant=variant, global_clip=global_fit, crop_centered=local_fit,
                       grounded_crop_reference=grounded_fit,
                       external_images=len(paths), calibration_rows=int(cal.sum()),
                       evaluation_rows=int((~cal).sum()),
                       label_source='existing external CC3M/OWL-ViT calibration manifest',
                       benchmark_labels_used=False)
    (dest / 'calibration.json').write_text(json.dumps(calibration, indent=2) + '\n')
    return global_fit, local_fit, grounded_fit


def main():
    global OUT, EXTERNAL, WORKERS, VIEW_BATCH, IMAGE_BATCH
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', required=True, choices=['vitl14', 'vitl14_openai', 'vitl14_laion2b', 'vith14_laion2b', 'siglip', 'siglip_vitb16', 'siglip2', 'siglip2_vitb32', 'siglip2_vitl16'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output-root', type=Path, default=ROOT / 'outputs/reproduction/backbone_transfer')
    ap.add_argument('--external-csv', type=Path, default=EXTERNAL)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--image-batch-size', type=int, default=8)
    ap.add_argument('--view-batch-size', type=int, default=32)
    ap.add_argument('--check-inputs', action='store_true')
    args = ap.parse_args()
    OUT, EXTERNAL = args.output_root, args.external_csv
    WORKERS, VIEW_BATCH, IMAGE_BATCH = args.workers, args.view_batch_size, args.image_batch_size
    if min(VIEW_BATCH, IMAGE_BATCH) < 1 or WORKERS < 0:
        raise SystemExit('Batch sizes must be positive and workers nonnegative')
    required = {**checkpoint_inputs('NegSplit', args.checkpoint), 'external CC3M pairs': EXTERNAL}
    for ds in ['coco', 'voc']:
        required[f'{ds} MCQ rows'] = b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt'
        for fold in range(5):
            required[f'{ds} fold {fold}'] = ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json'
    require_inputs(required)
    frame = pd.read_csv(EXTERNAL)
    if not {'image_path', 'image_id', 'object', 'split', 'present'}.issubset(frame.columns):
        raise SystemExit('External CSV lacks required presence-calibration columns')
    missing = [path for path in frame.image_path.unique() if not Path(path).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} external images are inaccessible; first: {missing[:3]}')
    if args.check_inputs:
        print('Transfer MCQ input checks passed; no models loaded. MCQ image paths checked during loading.')
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use srun on an allocated GPU.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, prep, tok, model_name, pretrained = load_variant(args.variant, args.device)
    for p in model.parameters(): p.requires_grad_(False)
    concepts = concept_features(b.NAMES, model, tok, args.device)
    scale = float(model.logit_scale.exp().detach())
    global_fit, local_fit, reference = external_calibration(
        args.variant, model, prep, concepts, scale, args.device)
    parser, parser_tok = load_negsplit(args.checkpoint, device=args.device)
    results = []
    dest = OUT / args.variant
    (dest / 'MCQ_COMPLETE').unlink(missing_ok=True)
    (dest / 'mcq_protocol.json').write_text(json.dumps(dict(
        variant=args.variant, model=model_name, pretrained=pretrained,
        environment=runtime_metadata(args.checkpoint), external_sha256=file_sha256(EXTERNAL),
        lambda_fixed=.3, permutations=24, workers=WORKERS, image_batch_size=IMAGE_BATCH,
        view_batch_size=VIEW_BATCH, precision='float32; TF32 disabled',
        calibration='fresh encoder-specific external CC3M refit; no benchmark answer fitting'), indent=2))

    for ds in ('coco', 'voc'):
        source = torch.load(b.ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt',
                            map_location='cpu', weights_only=True)
        rows = source['rows']; n = len(rows) // 4
        if len(rows) != n * 4: raise AssertionError(f'{ds}: expected four options per question')
        captions = [r['caption'] for r in rows]
        with torch.inference_mode(): parsed = parse_captions(captions, parser, parser_tok, device=args.device)
        routes = {'bare': 'pure_negative', 'hybrid': 'hybrid', 'positive': 'positive_only'}
        for r, p in zip(rows, parsed): r['negsplit'] = p; r['caption_type'] = routes[p['route']]
        kinds, pos, neg = metadata(rows)
        raw_paths = resolve_rows(rows, ds)
        unique_paths = sorted(set(raw_paths)); path_id = {p: i for i, p in enumerate(unique_paths)}
        qi = np.asarray([path_id[p] for p in raw_paths])
        feat = extract_features(unique_paths, model, prep, args.variant, ds, args.device, IMAGE_BATCH)
        if feat['crops'].shape[0] != len(unique_paths): raise AssertionError('MCQ image feature count mismatch')
        raw_evidence = localized_evidence(feat, concepts.cpu().numpy())
        question_image_ids = qi.reshape(n, 4)[:, 0]
        if not np.all(qi.reshape(n, 4) == question_image_ids[:, None]):
            raise ValueError('Options of an MCQ question must refer to the same image')
        object_evidence = map_evidence(raw_evidence[question_image_ids], local_fit, reference)

        text = encode(texts_for(rows, 2, 'positive'), model, tok, args.device).reshape(n*4, 2, -1)
        flat_pos = [x for group in pos for x in group]
        grounded = grounded_vectors(feat, np.repeat(qi, 1), flat_pos, concepts, scale, 'crops', args.device)
        native = (text * grounded[:, None, :]).sum(-1).reshape(n, 4, 2).permute(0, 2, 1).cpu().numpy()
        # Native full-caption CLIP baseline, using the original whole-image vector.
        raw_text = encode([c or '.' for c in captions], model, tok, args.device)
        raw_score = (raw_text * feat['original'][qi]).sum(-1).reshape(n, 4)
        baseline = np.repeat(raw_score[:, None, :], 2, axis=1)

        ecpr = score(native, kinds, pos, neg, object_evidence, reference['threshold'], 'current')
        phrases = [(p.get('neg_obj') or '').strip() if p['route'] == 'hybrid' else '' for p in parsed]
        unique_phrases = list(dict.fromkeys(x for x in phrases if x))
        phrase_id = {p: i for i, p in enumerate(unique_phrases)}
        phrase_features = encode(['a photo of a ' + p for p in unique_phrases], model, tok, args.device) if unique_phrases else None
        denied = denied_phrase_evidence(feat['original'], qi, phrases, phrase_features, phrase_id)
        eligible = np.isfinite(denied)
        fold = folds_for(ds, [rows[q*4]['image_path'] for q in range(n)])
        gt = np.asarray([r['correct_answer'] for r in rows[::4]], dtype=int)
        types = np.asarray([r['correct_answer_template'] for r in rows[::4]])
        corrected, gate_records = fixed_mcq_correction(ecpr, native, denied, fold, global_fit['threshold'])
        pd.DataFrame(gate_records).to_csv(dest / f'{ds}_gate_moments.csv', index=False)

        for name, values in [('plain_clip', baseline), ('current_correction', corrected)]:
            rec, correctness = metrics(values, gt, types)
            results.append(dict(variant=args.variant, model=model_name, pretrained=pretrained,
                                dataset=ds, method=name, accuracy=rec['uniform'], n=n,
                                positive=rec['positive'], negative=rec['negative'], hybrid=rec['hybrid']))
            np.savez_compressed(dest / f'{ds}_{name}_question_accuracy.npz',
                                correctness=correctness, gt=gt, types=types, fold=fold)
        pd.DataFrame(results).to_csv(dest / 'mcq_accuracy.csv', index=False)
        print(ds, results[-2]['accuracy'], results[-1]['accuracy'], flush=True)

    pd.DataFrame(results).to_csv(dest / 'mcq_accuracy.csv', index=False)
    (dest / 'MCQ_COMPLETE').write_text('Fresh variant features, external calibration, and current-correction MCQ scoring complete.\n')
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == '__main__': main()
