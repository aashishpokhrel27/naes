"""Fresh manuscript VALSE/NegRefCOCOg evaluation for one NegSplit checkpoint.

No historical predictions or endpoint caches are read. Missing images fail
preflight rather than silently shrinking the benchmark. --check-inputs does
not load models. VALSE uses native QuickGELU CLIP, bare/positive pair routing,
head queries, frozen external references and strict caption>foil comparison.
NegRefCOCOg uses one-template native/lexical/NegSplit region contrasts.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'negsplit'))
sys.path.insert(0, str(ROOT / 'pipeline/core/scripts'))
from paper_protocol import (CALIBRATION, checkpoint_inputs, require_inputs,
                            global_reference, file_sha256, runtime_metadata,
                            paired_cluster_interval)

HEAD_STOP = {'in', 'on', 'at', 'from', 'by', 'near', 'inside', 'outside', 'behind',
             'under', 'over', 'beside', 'with', 'of', 'visible', 'shown', 'pictured',
             'seen', 'present', 'included', 'found', 'here', 'there'}


def head_query(scope):
    words = []
    for word in (scope or '').split():
        if word.lower() in HEAD_STOP and words:
            break
        words.append(word)
    return ' '.join(words)


def corrected_pair(cap, foil, route_cap, route_foil, evidence, boundary, anchored=True):
    """Preserve every positive/hybrid native score; correct a clean bare side."""
    if route_cap == 'bare' and route_foil == 'positive':
        value = foil + 2 * (boundary - evidence) if anchored else 2 * boundary - evidence
        return value, foil, 'caption'
    if route_foil == 'bare' and route_cap == 'positive':
        value = cap + 2 * (boundary - evidence) if anchored else 2 * boundary - evidence
        return cap, value, 'foil'
    return cap, foil, 'none'


def resolve_image(filename, roots):
    name = Path(str(filename)).name
    for root in roots:
        for sub in ['', 'images', 'train2014', 'val2014', 'val2017']:
            candidate = root / sub / name
            if candidate.is_file():
                return candidate.resolve()
    return None


def input_entries(args):
    data = {}
    missing = []
    if 'valse' in args.benchmarks:
        source = json.loads(args.valse_json.read_text())
        source = source.items() if isinstance(source, dict) else enumerate(source)
        entries = []
        for key, entry in source:
            if entry.get('linguistic_phenomena', 'existence') != 'existence':
                continue
            if entry.get('mturk', {}).get('caption', 3) < 2:
                continue
            path = resolve_image(entry['image_file'], args.image_roots)
            if path is None:
                missing.append(f"VALSE {key}: {entry['image_file']}")
            entries.append((str(key), entry, path))
        if len(entries) != 505:
            raise SystemExit(f'Expected 505 agreement-filtered VALSE pairs, got {len(entries)}')
        data['valse'] = entries
    if 'negref' in args.benchmarks:
        entries = json.loads(args.negref_json.read_text())
        if len(entries) != 440:
            raise SystemExit(f'Expected 440 NegRefCOCOg expressions, got {len(entries)}')
        records = []
        for index, entry in enumerate(entries):
            path = resolve_image(entry['image'], args.image_roots)
            if path is None:
                missing.append(f"NegRefCOCOg {index}: {entry['image']}")
            if not any(box != entry['ref_bbox'] for box in entry['bbox_list']):
                raise SystemExit(f'NegRefCOCOg entry {index} has no distinct counterfactual region')
            records.append((str(index), entry, path))
        data['negref'] = records
    if missing:
        raise SystemExit(f'{len(missing)} images missing; add their directories to --image-roots. First entries:\n  ' + '\n  '.join(missing[:12]))
    return data


def aggregate(benchmark, details, args):
    output = []
    baseline = details[details.method == 'native_clip'].set_index('entry_key')
    cis = []
    for method, group in details.groupby('method', sort=False):
        output.append(dict(benchmark=benchmark, checkpoint=args.tag, method=method,
                           n=len(group), n_correct=int(group.correct.sum()),
                           accuracy=100 * group.correct.mean()))
        if method == 'native_clip':
            continue
        aligned = baseline.loc[group.entry_key]
        delta = group.correct.to_numpy(dtype=float) - aligned.correct.to_numpy(dtype=float)
        lo, hi = paired_cluster_interval(delta, group.image_group.to_numpy(), args.bootstrap_draws, args.seed)
        cis.append(dict(benchmark=benchmark, checkpoint=args.tag, method=method,
                        reference='native_clip', n=len(group), clusters=group.image_group.nunique(),
                        delta_pp=100 * delta.mean(), ci_low=lo, ci_high=hi))
    return output, cis


def valse(entries, args, parser, parser_tok):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from quickgelu_model import clip_model
    from negsplit import parse_captions
    import valse_existence_final as vf

    clip_device = args.valse_clip_device
    model, prep, tok = clip_model(clip_device)
    texts = [entry[field] for _, entry, _ in entries for field in ['caption', 'foil']]
    # Preserve the source evaluator's adjacent caption/foil parsing batches.
    parsed = parse_captions(texts, parser, parser_tok, device=args.device, batch_size=2)
    image_paths = sorted({str(path) for _, _, path in entries})
    image_lookup = {path: i for i, path in enumerate(image_paths)}
    images = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(image_paths), 16), desc='VALSE CLIP images'):
            pixels = []
            for path in image_paths[start:start + 16]:
                with Image.open(path) as image:
                    pixels.append(prep(image.convert('RGB')))
            images.append(F.normalize(model.encode_image(torch.stack(pixels).to(clip_device)).float(), dim=-1).cpu())
    images = torch.cat(images)

    def text_bank(strings):
        unique = sorted(set(strings))
        bank = {}
        with torch.inference_mode():
            for start in range(0, len(unique), 64):
                chunk = unique[start:start + 64]
                features = F.normalize(model.encode_text(tok(chunk).to(clip_device)).float(), dim=-1).cpu()
                bank.update(zip(chunk, features))
        return bank

    native_text = text_bank(texts)
    queries = []
    for i in range(len(entries)):
        cap, foil = parsed[2 * i:2 * i + 2]
        side = (cap if cap['route'] == 'bare' and foil['route'] == 'positive' else
                foil if foil['route'] == 'bare' and cap['route'] == 'positive' else None)
        queries.append(head_query(side.get('neg_obj')) if side else '')
    query_text = text_bank(['a photo of a ' + query for query in queries if query])
    detector = processor = None
    if not args.skip_detector:
        detector, processor = vf.load_open_vocab_detector(args.device, 'google/owlvit-base-patch32')
    clip_boundary = global_reference('openai', args.global_calibration)
    owl_boundary = float(json.loads(args.owl_calibration.read_text())['tau'])
    records = []
    for i, (key, entry, path) in enumerate(tqdm(entries, desc='VALSE pairs')):
        feature = images[image_lookup[str(path)]]
        cap_score = float(feature @ native_text[entry['caption']])
        foil_score = float(feature @ native_text[entry['foil']])
        pc, pf = parsed[2 * i:2 * i + 2]
        query = queries[i]
        clip_evidence = float(feature @ query_text['a photo of a ' + query]) if query else None
        owl_evidence = None
        if query and detector is not None:
            with Image.open(path) as image:
                owl_evidence = vf.open_vocab_confidence(image.convert('RGB'), query, detector, processor, args.device)
        variants = [('native_clip', None, None, False),
                    ('independent_reflection_clip', clip_evidence, clip_boundary, False),
                    ('counterpart_anchoring_clip', clip_evidence, clip_boundary, True)]
        if not args.skip_detector:
            variants.append(('counterpart_anchoring_owlvit', owl_evidence, owl_boundary, True))
        for method, evidence, boundary, anchored in variants:
            final_cap, final_foil, side = cap_score, foil_score, 'none'
            if evidence is not None:
                final_cap, final_foil, side = corrected_pair(cap_score, foil_score, pc['route'], pf['route'], evidence, boundary, anchored)
            records.append(dict(entry_key=key, image_group=path.name, method=method,
                                caption=entry['caption'], foil=entry['foil'],
                                route_caption=pc['route'], route_foil=pf['route'], query=query,
                                evidence=evidence, boundary=boundary, corrected_side=side,
                                native_caption_score=cap_score, native_foil_score=foil_score,
                                caption_score=final_cap, foil_score=final_foil,
                                correct=int(final_cap > final_foil), tie=int(final_cap == final_foil)))
    (args.out_dir / 'valse_parses.json').write_text(json.dumps(parsed))
    return pd.DataFrame(records)


def negref(entries, args, parser, parser_tok):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from quickgelu_model import clip_model
    from negsplit import parse_captions
    import negrefcocog_final as nf

    model, prep, tok = clip_model(args.device)
    parsed = parse_captions([entry['phrase'] for _, entry, _ in entries], parser, parser_tok, device=args.device)
    records = []
    with torch.inference_mode():
        for (key, entry, path), parse in tqdm(zip(entries, parsed), total=len(entries), desc='NegRefCOCOg regions'):
            with Image.open(path) as image:
                image = image.convert('RGB')
                regions = [nf.crop_patch(image, entry['ref_bbox']), nf.crop_patch(image, nf.get_bbox_neg(entry))]
                images = F.normalize(model.encode_image(torch.stack([prep(crop) for crop in regions]).to(args.device)).float(), dim=-1)
            cache = {}
            def sim(text):
                if text not in cache:
                    feature = F.normalize(model.encode_text(tok([text]).to(args.device)).float(), dim=-1)
                    cache[text] = (feature @ images.T)[0]
                return cache[text]
            native = sim(entry['phrase'])
            rule = nf.parse_phrase(entry['phrase'])
            rule_used = bool(rule['type'] != 'NUMBERING' and rule.get('core') and rule.get('violation'))
            rule_score = sim(rule['core']) - sim(rule['violation']) if rule_used else native
            used = bool(parse['route'] == 'hybrid' and parse.get('affirmed_raw') and parse.get('counterfactual'))
            # Same raw remainder and token-level counterfactual returned by NegSplit;
            # no semantic-class labels or task answers choose the scoring route.
            core = parse['affirmed_raw'] if used else ''
            counterfactual = parse['counterfactual'].rstrip('.') if used else ''
            ns_score = sim(core) - sim(counterfactual) if used else native
            for method, score, applied in [('native_clip', native, False),
                                           ('clause_parser_contrast', rule_score, rule_used),
                                           ('negsplit_one_template_contrast', ns_score, used)]:
                records.append(dict(entry_key=key, image_group=path.name, phrase=entry['phrase'],
                                    method=method, route=parse['route'], rule_type=rule['type'],
                                    applied=int(applied), core=core if method.startswith('negsplit') else '',
                                    counterfactual=counterfactual if method.startswith('negsplit') else '',
                                    positive_score=float(score[0]), negative_score=float(score[1]),
                                    correct=int(score[0] > score[1]), tie=int(score[0] == score[1])))
    (args.out_dir / 'negref_parses.json').write_text(json.dumps(parsed))
    return pd.DataFrame(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--image-roots', type=Path, nargs='+', required=True)
    ap.add_argument('--benchmarks', default='valse,negref')
    ap.add_argument('--valse-json', type=Path, default=HERE / 'existence.json')
    ap.add_argument('--negref-json', type=Path, default=HERE / 'NegRefCOCOg.json')
    ap.add_argument('--global-calibration', type=Path, default=CALIBRATION)
    ap.add_argument('--owl-calibration', type=Path, default=ROOT / 'configs/owlvit_calibration.json')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--valse-clip-device', choices=['cpu', 'cuda'], default='cpu',
                    help='CPU matches the historical VALSE native/evidence encoding; parser/detector use --device')
    ap.add_argument('--skip-detector', action='store_true', help='produce a partial VALSE table with CLIP evidence only')
    ap.add_argument('--bootstrap-draws', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261006)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--check-inputs', action='store_true')
    args = ap.parse_args()
    args.tag = args.tag or args.checkpoint.name
    args.benchmarks = [name.strip() for name in args.benchmarks.split(',') if name.strip()]
    if not args.benchmarks or set(args.benchmarks) - {'valse', 'negref'} or args.bootstrap_draws < 1:
        raise SystemExit('Choose benchmarks valse and/or negref and positive bootstrap draws')
    required = {**checkpoint_inputs('NegSplit', args.checkpoint),
                **{f'image root {i}': path for i, path in enumerate(args.image_roots)}}
    if 'valse' in args.benchmarks:
        required.update({'VALSE annotations': args.valse_json, 'global references': args.global_calibration,
                         'OWL-ViT calibration summary': args.owl_calibration})
    if 'negref' in args.benchmarks:
        required['NegRefCOCOg annotations'] = args.negref_json
    require_inputs(required)
    entries = input_entries(args)
    for name, data in entries.items():
        print(f'[input OK] {name}: {len(data)} examples; all images accessible; {len({p.name for _, _, p in data})} image clusters', flush=True)
    if 'valse' in entries:
        calibration = json.loads(args.owl_calibration.read_text())
        if calibration.get('detector') != 'google/owlvit-base-patch32' or float(calibration['tau']) != .06:
            raise SystemExit('Manuscript VALSE evaluator requires OWL-ViT base-patch32 at tau=0.06')
    if args.check_inputs:
        print('Input checks passed; no models loaded or experiments executed.')
        return
    import torch
    if (args.device == 'cuda' or args.valse_clip_device == 'cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; run inside your GPU allocation')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from negsplit import load_negsplit
    parser, parser_tok = load_negsplit(str(args.checkpoint), device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'COMPLETE').unlink(missing_ok=True)
    protocol = dict(checkpoint=args.tag, environment=runtime_metadata(args.checkpoint),
                    benchmarks=args.benchmarks, encoder='OpenAI CLIP ViT-B/32 QuickGELU float32',
                    device=args.device, valse_clip_device=args.valse_clip_device,
                    valse_parser_batch_size=2, negref_parser_batch_size=256,
                    bootstrap_draws=args.bootstrap_draws, bootstrap_seed=args.seed,
                    tie_policy='strict correct score greater than foil/counterfactual region; ties are errors',
                    valse_routes='correct only clean bare/positive pairs; other native scores preserved',
                    valse_query='denied phrase head before first preposition/participle',
                    valse_image_batch_size=16, valse_text_batch_size=64, negref_region_batch_size=2,
                    negref_scoring='raw affirmative remainder minus token-rewritten counterfactual; one unwrapped view',
                    detector_skipped=args.skip_detector)
    if 'valse' in entries:
        protocol.update(global_boundary=global_reference('openai', args.global_calibration),
                        global_calibration_sha256=file_sha256(args.global_calibration),
                        owl_calibration=calibration, owl_calibration_sha256=file_sha256(args.owl_calibration),
                        valse_annotations_sha256=file_sha256(args.valse_json))
    if 'negref' in entries:
        protocol['negref_annotations_sha256'] = file_sha256(args.negref_json)
    (args.out_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    summaries, intervals = [], []
    for name in ['valse', 'negref']:
        if name not in entries:
            continue
        details = (valse if name == 'valse' else negref)(entries[name], args, parser, parser_tok)
        details.to_csv(args.out_dir / f'{name}_details.csv', index=False)
        summary, ci = aggregate(name, details, args)
        summaries.extend(summary)
        intervals.extend(ci)
        pd.DataFrame(summaries).to_csv(args.out_dir / 'summary.csv', index=False)
        pd.DataFrame(intervals).to_csv(args.out_dir / 'paired_intervals.csv', index=False)
        print(pd.DataFrame(summary).to_string(index=False), flush=True)
    (args.out_dir / 'COMPLETE').write_text('Selected VALSE/NegRefCOCOg evaluations completed; compare with manuscript before claiming reproduction.\n')


if __name__ == '__main__':
    main()
