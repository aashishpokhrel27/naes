"""Standalone rebuild of grounded_reference_followup.py's calibrators.json
only -- the piece compute_fresh_tables.py actually reads
(`<out-dir>/<backbone>/grounded_reference/calibrators.json`, key `crops`,
used as the NAES boundary).

The original grounded_reference_followup.py also replays a historical
A/B/C0/.../E scoring pass over `poolfree_research_20261026` cached inputs to
report accuracy deltas for that follow-up's own writeup -- none of that is
needed to produce the one file compute_fresh_tables.py depends on, and
`poolfree_research_20261026` is not part of this release package. This
script keeps only the first half of that file: fit a presence/absence
sigmoid for t(object) . grounded_image(object) (the crop- and CSA-grounded
affirmative representations), using the SAME CC3M external pairs as
build_external_calibration.py, and write calibrators.json.

Run build_external_calibration.py first (needs its concepts.pt,
external_features.pt, calibrators.json in the same --out-dir/<backbone>).

Usage:
    python build_grounded_reference.py --backbone openai \
        --out-dir ../../cache/outputs/research_next
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
from research_next import load, fit_metrics, binary_metrics
from research_next_features import grounded_vectors


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=['laion', 'openai'], required=True)
    ap.add_argument('--out-dir', default=None,
                     help='must match build_external_calibration.py --out-dir; '
                          'defaults to cache/outputs/research_next')
    args = ap.parse_args()

    out_base = Path(args.out_dir) if args.out_dir else b.ISSUE / 'outputs/research_next'
    parent = out_base / args.backbone
    for needed in ['concepts.pt', 'external_features.pt', 'calibrators.json']:
        assert (parent / needed).exists(), (
            f'{parent / needed} missing -- run build_external_calibration.py '
            f'--backbone {args.backbone} --out-dir {out_base} first.')

    model, prep, tok = load(args.backbone)
    scale = float(model.logit_scale.exp())
    concepts = torch.load(parent / 'concepts.pt', weights_only=False, map_location='cpu')['concepts']
    features = torch.load(parent / 'external_features.pt', weights_only=False, map_location='cpu')

    import presence_calibration_factorial as pcf
    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if args.backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    frame = pd.read_csv(src / 'external_scores.csv')
    lookup = {p: i for i, p in enumerate(features['paths'])}
    ii = np.array([lookup[str(Path(p).resolve())] for p in frame.image_path])
    oo = np.array([b.NAMEIDX[o] for o in frame.object])
    pp = [(int(o),) for o in oo]
    cal = frame.split.to_numpy() == 'calibration'
    ev = ~cal

    dest = parent / 'grounded_reference'
    dest.mkdir(exist_ok=True)
    if (dest / 'calibrators.json').is_symlink():
        raise SystemExit(f'Refusing to overwrite linked calibration in {dest}; use a fresh --out-dir.')
    references = {}
    external = []
    for feature_source in ['crops', 'csa']:
        vec = grounded_vectors(features, ii, pp, concepts, scale, feature_source)
        evidence = (vec * concepts[oo]).sum(-1).numpy()
        fit = fit_metrics(evidence[cal], frame.present.to_numpy()[cal])
        assert fit['slope'] > 0
        references[feature_source] = fit
        external.append(dict(source=feature_source, **binary_metrics(evidence[ev], frame.present.to_numpy()[ev], fit)))

    (dest / 'calibrators.json').write_text(json.dumps(references, indent=2))
    pd.DataFrame(external).to_csv(dest / 'external_metrics.csv', index=False)
    for source, fit in references.items():
        print(f"[{source}]  threshold (c) = {fit['threshold']:.5f}  slope={fit['slope']:.4f}", flush=True)
    print(f'\nWrote {dest}/calibrators.json -- this is what compute_fresh_tables.py reads '
          f"(key 'crops') for the NAES boundary.", flush=True)


if __name__ == '__main__':
    main()
