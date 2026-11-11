"""Auto-downloadable CC3M mirror -> the manifest.csv cc3m_owlvit_label_shard.py
/ cc3m_presence_calibration.py expect (columns `filepath`, `image_id`).

Google's original CC3M release is just a TSV of `caption<TAB>image_url`
rows pointing at third-party-hosted images on the open web -- a large
fraction of those URLs are now dead, so reconstructing CC3M by walking that
TSV and scraping images is slow and lossy (commonly 10-30% image loss, and
getting worse every year as more links rot). That is NOT what this script
does.

Instead this downloads from `pixparse/cc3m-wds`
(https://huggingface.co/datasets/pixparse/cc3m-wds), a WebDataset-format
mirror of CC3M (img2dataset-built, images resized to shortest-edge <=512,
281GB across validation+train tar shards) hosted on the HF Hub -- a
genuinely stable, auto-downloadable source: no manual TSV-walking, no
scraping dead links. Only the `webdataset`/`huggingface_hub` libraries are
needed; no HF auth token required (public dataset).

This only needs the CALIBRATION/EVALUATION data cc3m_presence_calibration.py
samples object-presence pairs from -- it extracts individual .jpg + .txt
pairs out of however many shards you ask for and writes a manifest.csv, it
does not try to mirror the full 3.3M-image training split (unnecessary for
this use -- cc3m_presence_calibration.py only samples up to --n-images from
the manifest, default 150,000).

Usage:
    python cc3m_download_hf_mirror.py --out-dir ./cc3m_hf_mirror \\
        --split validation --num-shards 2 --max-images 150000
    # then:
    python cc3m_owlvit_label_shard.py --manifest ./cc3m_hf_mirror/manifest.csv \\
        --n-images 150000 --shard-idx 0 --num-shards 4 --device cuda
"""
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-dir', required=True, help='local directory to extract images + write manifest.csv into')
    ap.add_argument('--repo-id', default='pixparse/cc3m-wds',
                     help='HF Hub dataset repo (WebDataset-format CC3M mirror)')
    ap.add_argument('--split', choices=['validation', 'train'], default='validation',
                     help='validation is much smaller (~14k images) and usually enough for '
                          'a 150k-pair calibration sample is NOT reachable from validation alone -- '
                          'use --split train (many more, much larger download) if you need the full '
                          '--n-images 150000 default; validation is fine for a smaller --n-images run')
    ap.add_argument('--num-shards', type=int, default=1, help='how many .tar shards to download/extract '
                     '(each tar is roughly 1-10GB; start small)')
    ap.add_argument('--max-images', type=int, default=None, help='stop extracting once this many images '
                     'are written, even mid-shard (saves disk if you only need e.g. 150000)')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    images_dir = out_dir / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, hf_hub_download
    import webdataset as wds

    api = HfApi()
    files = api.list_repo_files(args.repo_id, repo_type='dataset')
    shard_files = sorted(f for f in files if f.startswith(f'cc3m-{args.split}-') and f.endswith('.tar'))
    if not shard_files:
        raise SystemExit(f'No shards found for split={args.split!r} in {args.repo_id} -- '
                          f'checked for files like cc3m-{args.split}-*.tar; repo listing changed?')
    shard_files = shard_files[:args.num_shards]
    print(f'Downloading {len(shard_files)} shard(s) from {args.repo_id} (split={args.split}): {shard_files}', flush=True)

    rows = []
    image_id = 0
    for shard_name in shard_files:
        local_tar = hf_hub_download(args.repo_id, shard_name, repo_type='dataset')
        print(f'  extracting {shard_name} ...', flush=True)
        dataset = wds.WebDataset(local_tar)
        for sample in dataset:
            key = sample['__key__']
            jpg_bytes = sample.get('jpg') or sample.get('jpeg') or sample.get('png')
            if jpg_bytes is None:
                continue
            dest = images_dir / f'{key}.jpg'
            dest.write_bytes(jpg_bytes)
            rows.append(dict(image_id=image_id, filepath=str(dest.resolve())))
            image_id += 1
            if image_id % 5000 == 0:
                print(f'    {image_id} images extracted', flush=True)
            if args.max_images and image_id >= args.max_images:
                break
        if args.max_images and image_id >= args.max_images:
            break

    manifest_path = out_dir / 'manifest.csv'
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image_id', 'filepath'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nWrote {manifest_path} ({len(rows)} images) and {len(rows)} .jpg files under {images_dir}', flush=True)
    print('Pass this manifest.csv to cc3m_owlvit_label_shard.py / cc3m_presence_calibration.py --manifest.', flush=True)


if __name__ == '__main__':
    main()
