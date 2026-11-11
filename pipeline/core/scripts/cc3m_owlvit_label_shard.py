"""
Sharded OWL-ViT labeling pass for cc3m_presence_calibration.py.

The OWL-ViT labeling loop (one image at a time, 80 category queries each) is
the bottleneck of cc3m_presence_calibration.py and is embarrassingly
parallel -- each image is independent. This script runs ONE shard of that
loop on ONE GPU; run --num-shards of these concurrently (one per GPU, via a
SLURM job array) to use multiple GPUs, then merge with
cc3m_presence_calibration.py --merge-shards.

Each shard independently re-samples the SAME n_images from the manifest with
the SAME fixed seed (cheap -- it's just a pandas .sample() call, not the
expensive part), then takes its own contiguous slice of that list. This
keeps every shard self-contained (no shared state needed up front) while
guaranteeing all shards agree on the full image list and its order.

Usage (one call per shard, e.g. via --array=0-3 with $SLURM_ARRAY_TASK_ID):
    python cc3m_owlvit_label_shard.py \
        --manifest ../../retrieval/cc3m_data_5x/cc3m_manifest.csv \
        --n-images 150000 \
        --shard-idx 0 --num-shards 4 \
        --device cuda
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import presence_calibration_factorial as pcf  # noqa: E402  (reuse NAMES, log)

SEED = 20261009


def detect_shard(paths, device):
    from transformers import OwlViTForObjectDetection, OwlViTProcessor
    proc = OwlViTProcessor.from_pretrained('google/owlvit-base-patch32', local_files_only=True)
    det = OwlViTForObjectDetection.from_pretrained('google/owlvit-base-patch32', local_files_only=True).eval().to(device)
    conf = torch.zeros(len(paths), len(pcf.NAMES))
    post = getattr(proc, 'post_process_grounded_object_detection', None) or proc.post_process_object_detection
    with torch.no_grad():
        for i, p in enumerate(paths):
            image = Image.open(p).convert('RGB')
            inp = proc(text=[pcf.NAMES], images=image, return_tensors='pt').to(device)
            result = post(outputs=det(**inp), threshold=0.0, target_sizes=torch.tensor([image.size[::-1]], device=device))[0]
            labels, scores = result['labels'].cpu(), result['scores'].cpu()
            for label, score in zip(labels.tolist(), scores.tolist()):
                conf[i, label] = max(float(conf[i, label]), score)
            if i % 500 == 0:
                pcf.log(f'  shard images {i}/{len(paths)}')
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--n-images', type=int, default=150000)
    ap.add_argument('--shard-idx', type=int, required=True)
    ap.add_argument('--num-shards', type=int, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir', default=None,
                    help='defaults to cache/outputs/cc3m_presence_calibration/shards')
    args = ap.parse_args()
    device = args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu'

    out = Path(args.out_dir) if args.out_dir else pcf.ISSUE / 'outputs/cc3m_presence_calibration/shards'
    out.mkdir(parents=True, exist_ok=True)
    shard_file = out / f'shard_{args.shard_idx}_of_{args.num_shards}.pt'
    if shard_file.exists():
        pcf.log(f'{shard_file} already exists -- skipping (delete it to force a rerun)')
        return

    man = pd.read_csv(args.manifest)
    man = man.sample(n=min(args.n_images, len(man)), random_state=SEED).reset_index(drop=True)
    total = len(man)
    per_shard = -(-total // args.num_shards)  # ceil div
    start, end = args.shard_idx * per_shard, min((args.shard_idx + 1) * per_shard, total)
    assert 0 <= start < end <= total, f'empty/invalid shard range [{start},{end}) of {total} -- check --num-shards'

    paths = man['filepath'].iloc[start:end].tolist()
    image_ids = man['image_id'].iloc[start:end].tolist()
    pcf.log(f'shard {args.shard_idx}/{args.num_shards}: images [{start}:{end}) of {total}, device={device}')

    conf = detect_shard(paths, device)
    torch.save(dict(image_ids=image_ids, paths=paths, conf=conf,
                    shard_idx=args.shard_idx, num_shards=args.num_shards,
                    start=start, end=end, total=total, n_images_requested=args.n_images, seed=SEED),
              shard_file)
    pcf.log(f'saved {shard_file}  ({len(paths)} images)')


if __name__ == '__main__':
    main()
