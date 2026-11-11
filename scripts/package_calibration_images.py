"""Prepare exact calibration image bytes as a separate local archive; no upload."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from prepare_release_assets import sha256
from setup_release import child, verify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets', type=Path, required=True)
    ap.add_argument('--cc3m-images', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise ValueError(f'Refusing to overwrite {args.out}')
    verify(args.assets.resolve(), args.cc3m_images.resolve())
    entries = json.loads((args.assets / 'calibration_images.json').read_text())['images']
    records = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, 'w:gz') as tar:
        for entry in entries:
            image = child(args.cc3m_images.resolve(), entry['path'])
            tar.add(image, arcname='calibration-images/' + entry['path'], recursive=False)
            source = image.with_suffix('.json')
            record = dict(path=entry['path'], sha256=entry['sha256'])
            if source.is_file():
                data = json.loads(source.read_text())
                for key in ['url', 'key', 'width', 'height', 'original_width', 'original_height']:
                    if key in data:
                        record[key] = data[key]
            records.append(record)
        encoded = (json.dumps(dict(description='Exact local calibration images; original source metadata where available.',
                                   images=records), indent=2) + '\n').encode()
        info = tarfile.TarInfo('calibration-images/sources.json'); info.size = len(encoded)
        tar.addfile(info, io.BytesIO(encoded))
    args.out.with_suffix(args.out.suffix + '.sha256').write_text(f'{sha256(args.out)}  {args.out.name}\n')
    print(f'Prepared {len(entries)} verified images: {args.out}')
    print('Local candidate only. No upload or public redistribution performed.')


if __name__ == '__main__':
    main()
