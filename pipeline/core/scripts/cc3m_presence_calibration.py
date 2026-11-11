"""
CC3M version of presence_calibration_factorial.py's sigmoid-fit NAES boundary
-- same method (fit_sigmoid: logistic regression of CLIP evidence against
present/absent labels, boundary = the fitted model's 50% crossing point),
same CLIP backbone (OpenAI QuickGELU ViT-B/32), different image source.

presence_calibration_factorial.py gets present/absent labels from COCO's own
instance annotations ("not annotated" == "absent", a stated proxy). CC3M has
no such dense annotation, so there is no annotation-based absence label
available for it. Instead, this script uses OWL-ViT's OWN detection
confidence as an independent label source:
    present = OWL-ViT confidently detects the category  (conf >= PRESENT_TAU)
    absent  = OWL-ViT confidently does NOT detect it     (conf <= ABSENT_TAU)
    (anything in between is ambiguous and dropped, not labeled either way)

This cross-checks CLIP (the system being calibrated) against a SEPARATE,
independently-trained detector (the label source) on images with zero
category or dataset overlap with COCO/VOC -- a genuinely external
calibration, unlike presence_calibration_factorial.py's COCO-sourced one.

Reuses presence_calibration_factorial.py's clip_model(), fit_sigmoid(),
calibrate(), and OWL-ViT loading code unchanged, so the actual calibration
math is identical to the paper's method -- only sample_pairs() is CC3M-native.

The OWL-ViT labeling pass itself is run separately (and shardable across
multiple GPUs) by cc3m_owlvit_label_shard.py -- run that for every shard
first, then this script merges the shards and does the balanced sampling +
CLIP scoring + sigmoid fit.

Usage (after running cc3m_owlvit_label_shard.py for every shard):
    python cc3m_presence_calibration.py \
        --manifest ../../retrieval/cc3m_data_5x/cc3m_manifest.csv \
        --n-images 150000 \
        --num-shards 4 \
        --per-state 20
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import presence_calibration_factorial as pcf  # noqa: E402  (reuse clip_model/fit_sigmoid/calibrate/NAMES as-is)

PRESENT_TAU = 0.3   # well above the paper's own calibrated OWL-ViT detection threshold (0.06) -- confident positive
ABSENT_TAU = 0.01   # well below it -- confident negative
# anything in (ABSENT_TAU, PRESENT_TAU) is ambiguous and dropped, not forced into either label


def load_merged_shards(shards_dir, n_images, num_shards):
    """Loads and concatenates cc3m_owlvit_label_shard.py's outputs, in shard-index
    order, so the combined (paths, image_ids, conf) matches what a single
    unsharded detect_all() pass over the same --n-images would have produced."""
    parts = []
    for i in range(num_shards):
        f = shards_dir / f'shard_{i}_of_{num_shards}.pt'
        if not f.exists():
            raise SystemExit(f'Missing {f} -- run cc3m_owlvit_label_shard.py for every shard '
                             f'(--shard-idx 0..{num_shards-1} --num-shards {num_shards}) before merging.')
        parts.append(torch.load(f, weights_only=True))
    assert all(p['n_images_requested'] == n_images for p in parts), \
        'shards were built with a different --n-images than requested here'
    assert all(p['total'] == parts[0]['total'] for p in parts), 'shards disagree on total sample size'
    assert [p['start'] for p in parts] == sorted(p['start'] for p in parts), 'pass shards in index order'
    paths = [p for part in parts for p in part['paths']]
    image_ids = [i for part in parts for i in part['image_ids']]
    conf = torch.cat([part['conf'] for part in parts], dim=0)
    assert len(paths) == parts[0]['total'], f"merged {len(paths)} images, expected {parts[0]['total']}"
    pcf.log(f'merged {num_shards} shards: {len(paths)} images total')
    return paths, image_ids, conf


def sample_pairs_cc3m(manifest_csv, out, n_images, per_state, num_shards, seed=20261009):
    cache = out / 'manifest.csv'
    if cache.exists():
        return pd.read_csv(cache), json.loads((out / 'sampling.json').read_text())

    rng = np.random.default_rng(seed)
    paths, image_ids, conf = load_merged_shards(out / 'shards', n_images, num_shards)

    ids = np.arange(len(paths))
    rng.shuffle(ids)
    cutoff = len(ids) // 2
    pools = {'calibration': ids[:cutoff], 'evaluation': ids[cutoff:]}
    categories = list(range(len(pcf.NAMES)))
    rng.shuffle(categories)
    seen = set(categories[:40])

    records = []
    shortfalls = []
    for split, pool in pools.items():
        for cid in range(len(pcf.NAMES)):
            if split == 'calibration' and cid not in seen:
                continue
            for label in [0, 1]:
                if label == 1:
                    eligible = [int(i) for i in pool if conf[i, cid] >= PRESENT_TAU]
                else:
                    eligible = [int(i) for i in pool if conf[i, cid] <= ABSENT_TAU]
                rng.shuffle(eligible)
                selected = eligible[:per_state]
                for i in selected:
                    records.append(dict(image_id=int(image_ids[i]), image_path=paths[i], object=pcf.NAMES[cid],
                                        present=label, split=split, seen_category=cid in seen,
                                        max_relative_area=0.0, owlvit_label_confidence=float(conf[i, cid])))
                if len(selected) < per_state:
                    shortfalls.append((pcf.NAMES[cid], split, label, len(selected)))

    if shortfalls:
        pcf.log(f'[WARN] {len(shortfalls)} (category, split, label) cells short of per_state={per_state} '
                f'-- common in a random CC3M sample this size for rare categories; increase --n-images if this '
                f'matters for a specific category. Shortfalls: {shortfalls[:10]}{"..." if len(shortfalls) > 10 else ""}')

    d = pd.DataFrame(records)
    assert not set(d[d.split == 'calibration'].image_id) & set(d[d.split == 'evaluation'].image_id)
    meta = {'seed': seed, 'per_state': per_state, 'n_images_sampled': len(paths),
            'present_tau': PRESENT_TAU, 'absent_tau': ABSENT_TAU,
            'label_source': 'OWL-ViT (google/owlvit-base-patch32) detection confidence -- '
                            'independent of CLIP/COCO annotations; present=conf>=PRESENT_TAU, '
                            'absent=conf<=ABSENT_TAU, ambiguous middle dropped',
            'calibration_categories': sorted(pcf.NAMES[c] for c in seen),
            'heldout_categories': sorted(pcf.NAMES[c] for c in range(len(pcf.NAMES)) if c not in seen),
            'n_shortfall_cells': len(shortfalls)}
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(cache, index=False)
    (out / 'sampling.json').write_text(json.dumps(meta, indent=2) + '\n')
    pcf.log(f'CC3M external pairs: {len(d)}, unique images: {d.image_id.nunique()}')
    return d, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--n-images', type=int, default=150000,
                    help='CC3M images the OWL-ViT label shards were run over (must match the shard jobs)')
    ap.add_argument('--num-shards', type=int, required=True,
                    help='how many cc3m_owlvit_label_shard.py shards to merge (must match --array size used)')
    ap.add_argument('--per-state', type=int, default=20)
    ap.add_argument('--replay', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)

    out = pcf.ISSUE / 'outputs/cc3m_presence_calibration'
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pcf.log(f'device={device}')

    d, meta = sample_pairs_cc3m(args.manifest, out, args.n_images, args.per_state, args.num_shards)
    if args.replay and (out / 'external_scores.csv').exists():
        d = pd.read_csv(out / 'external_scores.csv')
        concepts = torch.load(out / 'concept_features.pt', weights_only=True)
    else:
        d, concepts = pcf.score_external(d, out, device)

    fits = pcf.calibrate(d, out)
    pcf.log(pd.read_csv(out / 'external_metrics.csv').query(
        "group in ['all','seen_categories','heldout_categories']").to_string(index=False))

    for source, fit in fits.items():
        pcf.log(f"\n[{source}]  threshold (c) = {fit['threshold']:.5f}   "
                f"(paper's COCO-sourced value for comparison: 0.20937873658092734)")

    pcf.log('CC3M presence calibration complete. '
            'calibrators.json has the fitted boundary for use as `c` in the NAES reflection formula.')


if __name__ == '__main__':
    main()
