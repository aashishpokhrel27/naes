"""
retrieval/msrvtt_clip_baseline.py

Step 1 of the MSR-VTT retrieval line of work, per explicit request: get a
PLAIN CLIP baseline (openai ViT-B/32, no decomposer, no ensembling, no
correction of any kind) on MSR-VTT text->video retrieval, and check it
against PeakPatch's own reported CLIP MSR-VTT baseline (R@1=23.8%,
R@5=45.9%, their Table 2) BEFORE adding any correction on top -- if this
doesn't land close to their number, the video representation itself needs
fixing first; no point tuning corrections on top of a baseline that
doesn't match the reference point everything else in this project is
compared against.

MSRvtt.csv has a DIFFERENT schema from COCO.csv (image_id is a string
video id, not an int; one hybrid caption per row, not several caption
variants) -- eval_branch_ablation_decomposer_v2.py's load_rows() assumes
COCO.csv's schema and does not work on this file, hence a dedicated
script rather than reusing that one directly. Object-resolution/decomposer
correction logic is NOT reused here on purpose -- this step is baseline
only, correction comes after the baseline is confirmed to match.

FRAME SAMPLING -- this is a real methodology choice being made here, not
inherited from a benchmark's own published features (raw video in, no
pre-extracted frame set provided), so it needs to be stated explicitly
rather than omitted the way PeakPatch/SWNT can omit it (they never touch
video at all, they consume NegBench's already-fixed video representation).
Default: --n-frames uniformly-spaced frames per video, CLIP-encoded
independently, embeddings mean-pooled and renormalized into one
per-video vector. --n-frames 1 gives a single middle-frame baseline if
you want to try that convention instead.

Usage:
  python3 msrvtt_clip_baseline.py \\
      --msrvtt-csv MSRvtt.csv \\
      --video-root ~/Desktop/neat/neat_c/NEAT/raw_data/videos/TestVideo \\
      --clip-model ViT-B-32 --clip-pretrained openai \\
      --n-frames 4 \\
      --cache-dir ./cache_msrvtt \\
      --out-dir ./outputs_msrvtt_baseline
"""
import argparse
import ast
import hashlib
import os
from pathlib import Path

import cv2
import open_clip
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ImageEncoder, R_AT_K, _norm, encode_texts, parse_list

# PeakPatch's own reported CLIP baseline, MSR-VTT, ViT-B/32 (Table 2) --
# the target this script checks against, not something computed here.
PEAKPATCH_CLIP_MSRVTT = {"R@1": 23.8, "R@5": 45.9}


def resolve_video(video_id_or_path, root):
    base = os.path.basename(video_id_or_path)
    if not base.endswith(".mp4"):
        base = base + ".mp4"
    for c in (video_id_or_path, os.path.join(root, video_id_or_path),
             os.path.join(root, base)):
        if os.path.isfile(c):
            return c
    return os.path.join(root, base)


def extract_frames(path, n_frames):
    """Uniformly-spaced frame indices across the decoded video, returned as
    (frames, failed). Uses OpenCV (cv2.VideoCapture), not
    torchvision.io.read_video -- recent torchvision releases (0.28 here)
    removed the built-in video backend entirely (AttributeError, not a
    codec failure), so this needs a dependency that's actually present.
    Falls back to a single black frame (rather than dropping the row,
    which would corrupt R@k indexing) if decoding fails -- failed=True
    flags this so the caller can count and report it, instead of the
    fallback silently blending into normal results."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        print(f"    [WARN] {path}: cv2 could not open file")
        return [Image.new("RGB", (224, 224))], True
    t = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if t <= 0:
        cap.release()
        print(f"    [WARN] {path}: 0 frames reported")
        return [Image.new("RGB", (224, 224))], True
    if n_frames == 1:
        idxs = [t // 2]
    else:
        idxs = [round(i * (t - 1) / max(1, n_frames - 1)) for i in range(n_frames)]
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame_bgr = cap.read()
        if not ok:
            continue
        frames.append(Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        print(f"    [WARN] {path}: cv2 opened the file but no frame could be read")
        return [Image.new("RGB", (224, 224))], True
    return frames, False


def encode_videos(video_paths, n_frames, enc, prep, device, batch_size=32):
    """Row i corresponds to video_paths[i]. Extracts n_frames per video,
    CLIP-encodes every frame across all videos in flat batches (for GPU
    efficiency), then mean-pools + renormalizes per video."""
    all_frames, owner = [], []
    n_failed = 0
    print(f"Extracting {n_frames} frame(s) per video from {len(video_paths)} videos")
    for vi, p in enumerate(tqdm(video_paths, desc="  decode")):
        frames, failed = extract_frames(p, n_frames)
        if failed:
            n_failed += 1
        for f in frames:
            all_frames.append(prep(f.convert("RGB")))
            owner.append(vi)
    owner = torch.tensor(owner)
    if n_failed:
        print(f"\n  [SUMMARY] {n_failed}/{len(video_paths)} videos FAILED to decode "
              f"(missing file or unreadable codec) and were zero/blank-filled instead "
              f"of dropped -- this many identical blank embeddings WILL corrupt R@k via "
              f"ties. Fix the underlying file/codec issue before trusting the R@k below "
              f"if this number is more than a handful.\n")

    print(f"Encoding {len(all_frames)} total frames with CLIP")
    chunks = []
    with torch.no_grad():
        for i in tqdm(range(0, len(all_frames), batch_size), desc="  frame-encode"):
            batch = torch.stack(all_frames[i:i + batch_size]).to(device)
            chunks.append(enc(batch).float().cpu())
    frame_embs = torch.cat(chunks)

    dim = frame_embs.shape[1]
    video_embs = torch.zeros(len(video_paths), dim)
    for vi in range(len(video_paths)):
        mask = owner == vi
        video_embs[vi] = frame_embs[mask].mean(dim=0)
    return _norm(video_embs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msrvtt-csv", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--n-frames", type=int, default=4)
    ap.add_argument("--image-batch-size", type=int, default=32)
    ap.add_argument("--cache-dir", default="./cache_msrvtt")
    ap.add_argument("--out-dir", default="./outputs_msrvtt_baseline")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading MSRvtt.csv")
    df = pd.read_csv(args.msrvtt_csv)
    n = len(df)
    video_ids = df["image_id"].astype(str).tolist()
    video_paths = [resolve_video(vid, args.video_root) for vid in
                  df["filepath"].tolist()]
    missing = [p for p in video_paths if not os.path.isfile(p)]
    if missing:
        print(f"  [WARN] {len(missing)}/{n} referenced videos not found under --video-root "
              f"(e.g. {missing[0]}) -- these will be zero-filled, not dropped")
    captions = [str(parse_list(c)[0]) for c in df["captions"].tolist()]
    print(f"  {n} videos, {n} queries (1 caption per video)")

    print(f"\nLoading CLIP ({args.clip_model}, {args.clip_pretrained})")
    clip_model, _, prep = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained)
    clip_tok = open_clip.get_tokenizer(args.clip_model)
    clip_model.eval().to(device)
    for p in clip_model.parameters():
        p.requires_grad = False
    enc = ImageEncoder(clip_model)
    if torch.cuda.device_count() > 1:
        enc = nn.DataParallel(enc)
    enc.eval()

    vkey = hashlib.sha1(
        f"{args.clip_model}|{args.clip_pretrained}|{args.n_frames}|{n}|"
        f"{video_paths[0]}|{video_paths[-1]}".encode()).hexdigest()[:12]
    vc = cache / f"msrvtt_video_{vkey}.pt"
    if vc.exists():
        print(f"Loading cached video embeddings {vc}")
        video_embs = torch.load(vc, weights_only=True)
    else:
        video_embs = encode_videos(video_paths, args.n_frames, enc, prep, device,
                                   args.image_batch_size)
        torch.save(video_embs, vc)

    print(f"\nEncoding {n} baseline captions (plain CLIP, single template, no correction)")
    text_embs = encode_texts(captions, clip_model, clip_tok, device)

    print("\nRanking (query = caption, gallery = all videos, target = its own video)")
    sims = text_embs @ video_embs.t()  # (n_queries, n_videos)
    targets = torch.arange(n)
    ranks = (sims > sims.gather(1, targets.unsqueeze(1))).sum(1) + 1

    result = {f"R@{k}": (ranks <= k).float().mean().item() * 100 for k in R_AT_K}

    print(f"\n{'='*60}")
    print(f"MSR-VTT CLIP baseline ({args.clip_model}, {args.clip_pretrained}, "
          f"{args.n_frames} frame(s)/video, n={n} queries)")
    for k in R_AT_K:
        print(f"  R@{k}: {result[f'R@{k}']:.3f}%")
    print(f"\nPeakPatch's reported CLIP MSR-VTT baseline: "
          f"R@1={PEAKPATCH_CLIP_MSRVTT['R@1']}%  R@5={PEAKPATCH_CLIP_MSRVTT['R@5']}%")
    print(f"Delta:  R@1 {result['R@1'] - PEAKPATCH_CLIP_MSRVTT['R@1']:+.2f}pp   "
          f"R@5 {result['R@5'] - PEAKPATCH_CLIP_MSRVTT['R@5']:+.2f}pp")
    print(f"{'='*60}")

    import csv as csv_mod
    with open(out / "msrvtt_baseline_result.csv", "w", newline="") as f:
        w = csv_mod.DictWriter(f, fieldnames=["n_frames"] + [f"R@{k}" for k in R_AT_K])
        w.writeheader()
        w.writerow({"n_frames": args.n_frames, **result})
    print(f"\nWrote {out}/msrvtt_baseline_result.csv")


if __name__ == "__main__":
    main()
