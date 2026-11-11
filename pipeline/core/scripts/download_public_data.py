"""Downloads + extracts the two raw datasets this release package needs that
DO have stable, direct, official public URLs: COCO val2017 (images +
annotations) and VOC2007 (images + annotations, train/val + test).

Does NOT attempt MSR-VTT (videos): the dataset's original official host
(ms-multimedia-challenge.com / the original MSR-VTT release) is no longer
reliably reachable, and there is no current, official-ish, stable direct
download URL to hardcode here in good conscience. If you need MSR-VTT for
Table 4, you'll need to source the 1,000-video test split yourself (several
community mirrors exist on HF Hub / Kaggle at the time of writing, but none
of them are an official release, so none is hardcoded here -- verify
whichever one you use matches the actual TestVideo split before trusting
R-Neg@1/@5 numbers computed against it).

Usage:
    python download_public_data.py --out-dir ./data --datasets coco,voc
"""
import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    'coco_val2017_images': 'http://images.cocodataset.org/zips/val2017.zip',
    'coco_annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
    'voc2007_trainval': 'http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar',
    'voc2007_test': 'http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar',
}


def download(url, dest):
    if dest.exists():
        print(f'  {dest.name} already exists, skipping download', flush=True)
        return
    print(f'  downloading {url} -> {dest}', flush=True)

    def hook(block_num, block_size, total_size):
        done = block_num * block_size
        pct = min(100, done * 100 // total_size) if total_size > 0 else 0
        sys.stdout.write(f'\r    {pct}%  ({done // (1024 * 1024)} MB)')
        sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()


def extract(archive_path, dest_dir):
    print(f'  extracting {archive_path.name} -> {dest_dir}', flush=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path) as z:
            z.extractall(dest_dir)
    elif archive_path.suffix == '.tar':
        with tarfile.open(archive_path) as t:
            t.extractall(dest_dir)
    else:
        raise ValueError(archive_path)


def get_coco(out_dir):
    raw = out_dir / 'coco'
    raw.mkdir(parents=True, exist_ok=True)
    img_zip = raw / 'val2017.zip'
    ann_zip = raw / 'annotations_trainval2017.zip'
    download(URLS['coco_val2017_images'], img_zip)
    download(URLS['coco_annotations'], ann_zip)
    extract(img_zip, raw)
    extract(ann_zip, raw)
    print(f'  COCO val2017 images -> {raw / "val2017"}', flush=True)
    print(f'  COCO annotations    -> {raw / "annotations"}', flush=True)


def get_voc2007(out_dir):
    raw = out_dir / 'voc2007'
    raw.mkdir(parents=True, exist_ok=True)
    trainval_tar = raw / 'VOCtrainval_06-Nov-2007.tar'
    test_tar = raw / 'VOCtest_06-Nov-2007.tar'
    download(URLS['voc2007_trainval'], trainval_tar)
    download(URLS['voc2007_test'], test_tar)
    extract(trainval_tar, raw)
    extract(test_tar, raw)
    # Both tars extract into raw/VOCdevkit/VOC2007/{JPEGImages,Annotations,...},
    # merging (test images join trainval images under the same JPEGImages dir).
    print(f'  VOC2007 images      -> {raw / "VOCdevkit/VOC2007/JPEGImages"}', flush=True)
    print(f'  VOC2007 annotations -> {raw / "VOCdevkit/VOC2007/Annotations"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--datasets', default='coco,voc', help='comma-separated: coco,voc')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {d.strip() for d in args.datasets.split(',') if d.strip()}

    if 'coco' in wanted:
        print('[coco] val2017 images (~1GB) + annotations (~250MB)', flush=True)
        get_coco(out_dir)
    if 'voc' in wanted:
        print('[voc] VOC2007 trainval + test (~870MB total)', flush=True)
        get_voc2007(out_dir)

    print('\nDone. Point --coco-images at <out-dir>/coco/val2017 and --voc-images at '
          '<out-dir>/voc2007/VOCdevkit/VOC2007/JPEGImages when running '
          'build_mcq_cache_manifests.py.', flush=True)


if __name__ == '__main__':
    main()
