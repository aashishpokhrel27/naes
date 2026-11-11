"""Rebuilds two of the four pre-built cache artifacts compute_fresh_tables.py
needs, from data this release package already has (no cluster access
required):

1. `cache/outputs/localized_reflection/<backbone>/<ds>_evidence.pt`
   -- compute_fresh_tables.py only ever reads this dict's `paths` field (an
   ordered, deduplicated list of resolved COCO/VOC image file paths); it is
   not a genuinely derived artifact, just a path manifest. Rebuilt here by
   reading the unique `image_path` values out of the existing
   `retrieval/COCO-MCQ.csv` / `coco_detector_correction/VOC2007-MCQ.csv`
   and resolving each against the image directory you point at with
   `--coco-images` / `--voc-images`.

2. `cache/outputs/step2_exclusion/<ds>_score_inputs.pt` -- compute_fresh_tables.py
   only reads its `rows` field for `caption` / `correct_answer` /
   `correct_answer_template` / `image_path` (the `negsplit` / `caption_type`
   fields present in the original cache get overwritten with freshly-parsed
   values anyway -- see compute_fresh_tables.py's `mcq_table()`). This is
   already redundant with the MCQ CSVs: `mcq_held_out_minimal.load_mcq_rows()`
   (already in this package) parses a COCO-MCQ/VOC2007-MCQ CSV into exactly
   this row-dict schema, one row per caption_0..caption_3 column. Rebuilt
   here by calling that function directly.

Both outputs are written per-backbone (`openai` by default; `<backbone>` is
only relevant to item 1 above, and since the paths list is backbone-
independent in practice, it is written for `openai` and symlinked/copied for
`laion` too if `--backbones` includes it).

Usage:
    python build_mcq_cache_manifests.py \\
        --coco-images /path/to/coco/val2017 \\
        --voc-images /path/to/VOCdevkit/VOC2007/JPEGImages \\
        --out-dir ../../cache/outputs
"""
import argparse
import os
from pathlib import Path

import torch

from mcq_held_out_minimal import load_mcq_rows


def resolved_paths(csv_path, image_dir):
    """Unique image_path values from an MCQ CSV, resolved to actual files
    under image_dir by basename (matching mcq_held_out_minimal.resolve()'s
    own basename-fallback behavior), in first-seen order."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    seen = []
    missing = []
    seen_set = set()
    for rel in df['image_path']:
        base = os.path.basename(rel)
        if base in seen_set:
            continue
        seen_set.add(base)
        candidate = Path(image_dir) / base
        if candidate.is_file():
            seen.append(str(candidate.resolve()))
        else:
            missing.append(base)
    if missing:
        raise SystemExit(
            f'{len(missing)}/{len(seen) + len(missing)} images referenced by {csv_path} '
            f'not found under {image_dir} (checked by basename). First few missing: '
            f'{missing[:5]}. Point --coco-images/--voc-images at the directory that '
            f'actually contains these files (COCO val2017 images, or VOC2007 JPEGImages).')
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coco-images', required=True, help='directory containing COCO val2017 .jpg files')
    ap.add_argument('--voc-images', required=True, help='directory containing VOC2007 JPEGImages .jpg files')
    ap.add_argument('--coco-mcq', default=None, help='defaults to ../../retrieval/COCO-MCQ.csv')
    ap.add_argument('--voc-mcq', default=None, help='defaults to ../../coco_detector_correction/VOC2007-MCQ.csv')
    ap.add_argument('--out-dir', default=None, help='defaults to ../../cache/outputs')
    ap.add_argument('--backbones', default='openai,laion', help='comma-separated; which backbone subfolders '
                     'to write the paths-manifest copy under (the manifest itself does not depend on backbone)')
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir) if args.out_dir else here.parents[2] / 'cache/outputs'
    coco_mcq = Path(args.coco_mcq) if args.coco_mcq else here.parents[2] / 'retrieval/COCO-MCQ.csv'
    voc_mcq = Path(args.voc_mcq) if args.voc_mcq else here.parents[2] / 'coco_detector_correction/VOC2007-MCQ.csv'
    backbones = [b.strip() for b in args.backbones.split(',') if b.strip()]

    for ds, csv_path, image_dir in [('coco', coco_mcq, args.coco_images), ('voc', voc_mcq, args.voc_images)]:
        print(f'[{ds}] parsing {csv_path} into score_inputs rows ...', flush=True)
        # Resolve every image before writing either artifact. Never preserve
        # a source-machine absolute path in a newly built row manifest.
        paths = resolved_paths(csv_path, image_dir)
        by_name = {Path(path).name: path for path in paths}
        _, rows = load_mcq_rows(csv_path)
        for row in rows:
            row['image_path'] = by_name[Path(row['image_path']).name]
        step2_dir = out_dir / 'step2_exclusion'
        step2_dir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(rows=rows), step2_dir / f'{ds}_score_inputs.pt')
        print(f'  wrote {step2_dir / f"{ds}_score_inputs.pt"} ({len(rows)} rows)', flush=True)

        print(f'[{ds}] resolving image paths against {image_dir} ...', flush=True)
        for backbone in backbones:
            loc_dir = out_dir / 'localized_reflection' / backbone
            loc_dir.mkdir(parents=True, exist_ok=True)
            dest = loc_dir / f'{ds}_evidence.pt'
            if dest.is_symlink():
                raise SystemExit(f'Refusing to overwrite symlink {dest}; use a fresh --out-dir.')
            torch.save(dict(paths=paths), dest)
            print(f'  wrote {dest} ({len(paths)} unique images)', flush=True)

    print('\nDone. Note: this rebuilds only the `rows`/`paths` fields these two cache files are read for by '
          'compute_fresh_tables.py -- not the full original dict shape (which also carried a precomputed '
          '`evidence` bank in *_evidence.pt and extra bookkeeping in *_score_inputs.pt). Those extra fields '
          'are not read anywhere in this release package; everything else compute_fresh_tables.py needs is '
          'computed fresh from the raw images.', flush=True)


if __name__ == '__main__':
    main()
