"""Verify and install a prepared bundle into a clean release; no model inference."""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shutil
import shlex
import subprocess
import sys
from prepare_release_assets import sha256

ROOT = Path(__file__).resolve().parents[1]


def child(root, relative):
    key = PurePosixPath(relative)
    if key.is_absolute() or '..' in key.parts:
        raise ValueError(f'Unsafe asset path: {relative}')
    path = root.joinpath(*key.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Asset path escapes root: {relative}')
    return path


def verify(bundle, images):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest['format'] != 1:
        raise ValueError('Unsupported asset format')
    for entry in manifest['files']:
        path = child(bundle, entry['path'])
        if sha256(path) != entry['sha256']:
            raise ValueError(f'Asset checksum mismatch: {entry["path"]}')
    entries = json.loads((bundle / 'calibration_images.json').read_text())['images']
    for entry in entries:
        path = child(images, entry['path'])
        if sha256(path) != entry['sha256']:
            raise ValueError(f'Calibration image checksum mismatch: {entry["path"]}')
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets', type=Path, required=True, help='extracted asset directory')
    ap.add_argument('--cc3m-images', type=Path, required=True, help='root containing shard/image.jpg keys')
    ap.add_argument('--neat-data-dir', type=Path, required=True)
    ap.add_argument('--voc-images', type=Path, required=True, help='VOC2007 JPEGImages directory')
    ap.add_argument('--check-only', action='store_true', help='verify assets/images/benchmarks, write nothing')
    args = ap.parse_args()
    bundle, images = args.assets.resolve(), args.cc3m_images.resolve()
    manifest = verify(bundle, images)
    coco = args.neat_data_dir.resolve() / 'raw_data/images/val2017'
    videos = args.neat_data_dir.resolve() / 'raw_data/videos/TestVideo'
    # Check every benchmark image referenced in the released MCQ CSVs.
    for csvpath, root in [(ROOT / 'retrieval/COCO-MCQ.csv', coco),
                          (ROOT / 'coco_detector_correction/VOC2007-MCQ.csv', args.voc_images.resolve())]:
        with csvpath.open(newline='') as f:
            names = {Path(r['image_path']).name for r in csv.DictReader(f)}
        missing = [n for n in sorted(names) if not (root / n).is_file()]
        if missing:
            raise ValueError(f'{len(missing)} missing benchmark images under {root}: {missing[:5]}')
    if not videos.is_dir():
        raise ValueError(f'Missing video gallery directory: {videos}')
    for filename, gallery, field in [('COCO.csv', coco, 'image_id'), ('MSRvtt.csv', videos, 'filepath')]:
        with (ROOT / 'retrieval' / filename).open(newline='') as f:
            values = [row[field] for row in csv.DictReader(f)]
        names = [f'{int(v):012d}.jpg' for v in values] if field == 'image_id' else [Path(v).name for v in values]
        missing = [name for name in names if not (gallery / name).is_file()]
        if missing:
            raise ValueError(f'{len(missing)} missing gallery files under {gallery}: {missing[:5]}')
    print('Asset checksums, calibration images, MCQ images and all retrieval gallery files verified.')
    print('Video decoding, optional DeBERTa/training assets and VALSE image roots need their stage-specific checks.')
    if args.check_only:
        return
    # Plan every destination before making changes. Protect existing verified runs.
    writes = []
    for entry in manifest['files']:
        rel = entry['path']
        if rel.startswith('checkpoints/'):
            writes.append((child(bundle, rel), child(ROOT, rel), None))
        elif rel.startswith('configs/'):
            if sha256(child(ROOT, rel)) != entry['sha256']:
                raise ValueError(f'Package reference differs from bundle: {rel}')
    for backbone in ['openai', 'laion']:
        prefix = 'cc3m_presence_calibration' if backbone == 'openai' else 'laion2b/cc3m_presence_calibration'
        source = bundle / f'calibration/{backbone}/external_scores.csv'
        with source.open(newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            row['image_path'] = str(child(images, row['image_path']))
        writes.append((source, ROOT / f'cache/outputs/{prefix}/external_scores.csv', (fields, rows)))
        writes.append((bundle / f'calibration/{backbone}/grounded_reference.json',
                       ROOT / f'cache/outputs/research_next/{backbone}/grounded_reference/calibrators.json', None))
    for _, dest, _ in writes:
        if dest.exists() or dest.is_symlink():
            raise ValueError(f'Destination already exists: {dest}. Use a clean release copy.')
    for source, dest, table in writes:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if table is None:
            shutil.copyfile(source, dest)
        else:
            with dest.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=table[0]); writer.writeheader(); writer.writerows(table[1])
    subprocess.run([sys.executable, str(ROOT / 'pipeline/core/scripts/build_mcq_cache_manifests.py'),
                    '--coco-images', str(coco), '--voc-images', str(args.voc_images.resolve())], check=True)
    (ROOT / 'local_paths.env').write_text(
        '# Source this file before main-table shell commands.\n'
        'export NEAT_DATA_DIR=' + shlex.quote(str(args.neat_data_dir.resolve())) + '\n')
    print('Setup complete. Source local_paths.env; checkpoints are in checkpoints/. No experiment executed.')


if __name__ == '__main__':
    main()
