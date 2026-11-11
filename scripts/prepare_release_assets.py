"""Build a local, checksummed asset bundle without inference or image redistribution."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(checkpoints, destination, archive=False):
    if destination.exists():
        raise ValueError(f'Refusing to overwrite {destination}; choose a new --out-dir')
    sources = []
    for name in ['negsplit-scratch', 'negsplit-berttiny']:
        folder = checkpoints / name
        required = ['negsplit.pt', 'negsplit_meta.json', 'tokenizer.json']
        if name.endswith('berttiny'):
            required.append('base_tokenizer')
        for relative in required:
            source = folder / relative
            if not source.exists():
                raise ValueError(f'Missing checkpoint input: {source}')
            files = sorted(source.rglob('*')) if source.is_dir() else [source]
            for f in files:
                if f.is_file():
                    sources.append((f, Path('checkpoints') / name / f.relative_to(folder)))
    for backbone in ['openai', 'laion']:
        source = ROOT / f'cache/outputs/research_next/{backbone}/grounded_reference/calibrators.json'
        if not source.is_file():
            raise ValueError(f'Missing reference: {source}')
        sources.append((source, Path(f'calibration/{backbone}/grounded_reference.json')))
    for name in ['paper_calibration.json', 'owlvit_calibration.json']:
        sources.append((ROOT / 'configs' / name, Path('configs') / name))
    # Validate every calibration image and identify it with a portable relative key.
    manifests, images, hashes = {}, {}, {}
    for backbone in ['openai', 'laion']:
        relative = ('cc3m_presence_calibration' if backbone == 'openai'
                    else 'laion2b/cc3m_presence_calibration')
        with (ROOT / 'cache/outputs' / relative / 'external_scores.csv').open(newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            path = Path(row['image_path'])
            key = '/'.join(path.parts[-2:])
            if path not in hashes:
                hashes[path] = sha256(path)
            digest = hashes[path]
            if key in images and images[key]['sha256'] != digest:
                raise ValueError(f'Image key collision: {key}')
            images[key] = dict(path=key, sha256=digest, bytes=path.stat().st_size)
            row['image_path'] = key
        manifests[backbone] = (fields, rows)
    destination.mkdir(parents=True)
    for source, relative in sources:
        dest = destination / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)  # Dereference input symlinks, never reproduce them.
    for backbone, (fields, rows) in manifests.items():
        dest = destination / 'calibration' / backbone / 'external_scores.csv'
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (destination / 'calibration_images.json').write_text(json.dumps(
        dict(description='Exact image bytes required; not included in this bundle. Paths relative to --cc3m-images.',
             images=sorted(images.values(), key=lambda x: x['path'])), indent=2) + '\n')
    (destination / 'README.txt').write_text(
        'Local candidate release assets. Contains model weights, tokenizers, calibration pairs and fitted references.\n'
        'Images are not redistributed. calibration_images.json records exact required bytes.\n'
        'This bundle has not passed the separately scheduled anonymity/content review.\n'
        'OWL-ViT aggregate reference is included; original calibration source-ID provenance remains incomplete.\n')
    entries = [dict(path=str(p.relative_to(destination)), sha256=sha256(p), bytes=p.stat().st_size)
               for p in sorted(destination.rglob('*')) if p.is_file()]
    (destination / 'manifest.json').write_text(json.dumps(dict(format=1, files=entries), indent=2) + '\n')
    archive_path = None
    if archive:
        archive_path = destination.with_suffix('.tar.gz')
        if archive_path.exists():
            raise ValueError(f'Refusing to overwrite {archive_path}')
        with tarfile.open(archive_path, 'w:gz') as tar:
            tar.add(destination, arcname=destination.name)
        archive_path.with_suffix(archive_path.suffix + '.sha256').write_text(
            f'{sha256(archive_path)}  {archive_path.name}\n')
    return dict(files=len(entries), calibration_images=len(images),
                bundle=str(destination), archive=str(archive_path) if archive_path else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint-root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--archive', action='store_true')
    args = ap.parse_args()
    print(json.dumps(build(args.checkpoint_root.resolve(), args.out_dir.resolve(), args.archive), indent=2))


if __name__ == '__main__':
    main()
