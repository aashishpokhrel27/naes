"""Thin CLI wrapper around research_next.py's external() function, run
standalone (no NegSplit decomposition, no COCO/VOC scoring -- just the
external CC3M presence-calibration fit).

research_next.py itself has no usable standalone CLI entry for this: its
own `main()` additionally replays a specific historical run (asserts against
cached `localized_reflection_20261026`/`poolfree_research_20261026`/
`professor2_critical` artifacts that are not part of this release package and
are not needed to produce the calibration `compute_fresh_tables.py` actually
reads). This script calls only `external()` itself, which:
  1. extracts CLIP features for every image referenced in
     cache/outputs/cc3m_presence_calibration/external_scores.csv (built by
     cc3m_presence_calibration.py) -- `research_next_features.extract()`
     caches this as a side effect to `<out-dir>/<backbone>/external_features.pt`
  2. fits a sigmoid presence/absence boundary per evidence source (global
     image embedding, crop-centered, CSA-centered, two residual axes) against
     the OWL-ViT present/absent labels
  3. writes `<out-dir>/<backbone>/calibrators.json` (+ `concepts.pt`,
     `external_metrics.csv`, `external_evidence.csv`)

Run this BEFORE build_grounded_reference.py, which consumes exactly these
three files (`concepts.pt`, `external_features.pt`, `calibrators.json`).

Usage:
    python build_external_calibration.py --backbone openai \
        --out-dir ../../cache/outputs/research_next
"""
import argparse
from pathlib import Path

import torch

import research_next as rn
import research_next_features as rnf
import contextual_step1_eval as b
import presence_calibration_factorial as pcf
from ktn_paper_control import concept_features


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=['openai', 'laion'], required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', default=None,
                     help='defaults to cache/outputs/research_next '
                          '(the layout compute_fresh_tables.py / build_grounded_reference.py expect)')
    args = ap.parse_args()

    out_base = Path(args.out_dir) if args.out_dir else b.ISSUE / 'outputs/research_next'
    out_base.mkdir(parents=True, exist_ok=True)
    # research_next.external() and research_next_features.extract() both read
    # the plain module-global `OUT` name from their own modules -- rebinding
    # it here (rather than hardcoding a different folder inside those files)
    # keeps this a pure wrapper with no edits to the original research logic.
    rn.OUT = out_base
    rnf.OUT = out_base

    model, prep, tok = rn.load(args.backbone)
    for p in model.parameters():
        p.requires_grad_(False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    concepts = concept_features(b.NAMES, model, tok, device)

    src = pcf.ISSUE / ('outputs/cc3m_presence_calibration' if args.backbone == 'openai'
                        else 'outputs/laion2b/cc3m_presence_calibration')
    assert (src / 'external_scores.csv').exists(), (
        f'{src / "external_scores.csv"} not found -- run cc3m_presence_calibration.py '
        '(after cc3m_owlvit_label_shard.py) first.')
    import pandas as pd
    extframe = pd.read_csv(src / 'external_scores.csv')
    extpaths = sorted(extframe.image_path.unique())

    ext = rnf.extract(extpaths, model, prep, args.backbone, 'external', args.workers)
    fits, _ = rn.external(args.backbone, ext, concepts, model, tok)

    folder = out_base / args.backbone
    for source, fit in fits.items():
        print(f"[{source}]  threshold (c) = {fit['threshold']:.5f}  slope={fit['slope']:.4f}", flush=True)
    print(f'\nWrote {folder}/calibrators.json, concepts.pt, external_metrics.csv, external_evidence.csv', flush=True)
    print(f'(external_features.pt was cached as a side effect of extract() under the same folder)', flush=True)


if __name__ == '__main__':
    main()
