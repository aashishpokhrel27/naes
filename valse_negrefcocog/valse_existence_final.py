"""
final_results/valse_existence/valse_existence_final.py

FINAL, single-mechanism VALSE-Existence script (session summary, see
chat): one run reports BASELINE (plain CLIP, no correction) vs FIX
(detector-threshold mirror reflection) side by side, with latency for
both. Self-contained -- no imports from other project files.

RESULT THIS SESSION: baseline 72.28% -> fix 90.50% (OWLv2, tau=0.12,
externally calibrated on COCO ground truth, never VALSE -- see
calibrate_owlv2_tau_external.py in coco_detector_correction/ if you need
to recalibrate for a different detector backend).

THE FIX (score_pair_detector_polarity_reflection): one fixed image, one
caption, one foil, exactly one of which asserts presence (by
construction, only the negator differs).

    d = open_vocab_confidence(image, query_phrase)   -- from whichever
                                                          side is negated
    z = d - tau_owl
    S(asserts presence) = z
    S(asserts absence)  = -z

Mathematically the same N_c(E)=2c-E mirror-reflection operator as MCQ's
pure_negative branch, with E=d (detector confidence, not CLIP similarity)
and c=tau_owl (an externally-fixed threshold, not a percentile-calibrated
range). Beats the additive signed_strength() mechanism (89.70%, tested
earlier this session) with strictly less machinery: no lambda, no
clamping, no CLIP blending term.

Confirmed working across 4 detector backends this session (tau
recalibrated per detector via calibrate_owlv2_tau_external.py):
  OWLv2         tau=0.12  90.50%   121.7ms/query
  OWL-ViT       tau=0.06  82.97%    29.4ms/query
  YOLO-World    tau=0.03  78.61%    28.6ms/query
  Faster R-CNN  tau=0.19  68.12%    19.3ms/query  (closed-set; expected
                                                    to underperform, see
                                                    chat -- ~34% of
                                                    VALSE's nouns aren't
                                                    COCO categories)
OWLv2 is the default here; pass --owlv2-model/--tau-owl for another
backend (recalibrate tau first -- see calibrate_owlv2_tau_external.py).

Usage:
  python valse_existence_final.py \\
      --valse-json existence.json \\
      --image-root /cluster/medbow/gscratch/apokhrel/coco_images \\
      --min-mturk-agreement 2 \\
      --tau-owl 0.12 \\
      --owlv2-model google/owlv2-base-patch16-ensemble \\
      --out-dir ./outputs
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

CAPTION_KEY = "caption"
FOIL_KEY = "foil"
IMAGE_KEY = "image_file"
PHENOMENON_KEY = "linguistic_phenomena"
PHENOMENON_VALUE = "existence"
MTURK_KEY = "mturk"

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

NEGATORS = {
    "no", "not", "none", "nobody", "nothing", "never", "without", "nowhere",
    "neither", "nor", "lack", "lacks", "lacked", "lacking", "absent",
    "absence", "devoid", "empty", "missing", "misses", "noone",
    "hasn't", "haven't", "hadn't", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "weren't",
    "can't", "cannot", "won't", "wouldn't", "couldn't", "shouldn't", "mustn't",
}

COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife',
    'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
    'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A', 'toilet', 'N/A',
    'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]
NAME_TO_ID = {n.lower(): i for i, n in enumerate(COCO_INSTANCE_CATEGORY_NAMES)
              if n not in ("__background__", "N/A")}

_PHRASE_STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "there", "here",
    "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "of", "with", "without", "to", "for", "from", "by",
    "into", "onto", "near", "behind", "beside", "under", "over",
    "no", "not", "none", "any", "some", "all",
    "visible", "shown", "pictured", "present", "seen", "distinguish", "see",
    "can", "you", "and", "or",
    "photo", "picture", "image", "photograph", "scene",
    "does", "did", "has", "have", "had", "notice", "notably", "include",
    "includes", "included", "contain", "contains", "contained",
    "feature", "features", "featured", "it", "they",
}


def has_negator(caption):
    return bool(set(re.findall(r"[a-z']+", caption.lower())) & NEGATORS)


def resolve_image_path(entry, image_root):
    name = entry.get(IMAGE_KEY)
    if not name:
        return None
    base = os.path.basename(str(name))
    for sub in ("images", ""):
        cand = os.path.join(image_root, sub, base)
        if os.path.isfile(cand):
            return cand
    return None


def extract_query_phrase(text):
    if not text:
        return None
    t = re.sub(r"'s\b", "", str(text))
    t = re.sub(r"[.,;:!?]", " ", t)
    content = [w.lower() for w in re.findall(r"[a-zA-Z]+", t)
               if w.lower() not in _PHRASE_STOPWORDS]
    return content[0] if content else None


def load_open_vocab_detector(device, model_name="google/owlv2-base-patch16-ensemble"):
    if "owlv2" in model_name.lower():
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        processor = Owlv2Processor.from_pretrained(model_name)
        model = Owlv2ForObjectDetection.from_pretrained(model_name).eval().to(device)
    elif "yolo" in model_name.lower():
        from ultralytics import YOLO
        if "world" not in model_name.lower():
            raise ValueError(f"{model_name!r} needs a '-world'/'-worldv2' checkpoint")
        model = YOLO(model_name)
        model.to(device)
        return model, "yolo"
    elif "fasterrcnn" in model_name.lower() or "faster-rcnn" in model_name.lower() or \
            "faster_rcnn" in model_name.lower():
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2)
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
        model.eval().to(device)
        return model, "fasterrcnn"
    else:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
        processor = OwlViTProcessor.from_pretrained(model_name)
        model = OwlViTForObjectDetection.from_pretrained(model_name).eval().to(device)
    return model, processor


def open_vocab_confidence(pil_image, query_phrase, owlv2_model, owlv2_processor, device):
    if not query_phrase:
        return 0.0
    if owlv2_processor == "yolo":
        owlv2_model.set_classes([query_phrase])
        results = owlv2_model.predict(pil_image, conf=0.0, verbose=False, device=device)
        confs = results[0].boxes.conf
        return float(confs.max().item()) if len(confs) else 0.0
    if owlv2_processor == "fasterrcnn":
        p = query_phrase.lower().strip()
        cat_id = None
        for cand in (p, p.rstrip("s"), p + "s"):
            if cand in NAME_TO_ID:
                cat_id = NAME_TO_ID[cand]
                break
        if cat_id is None:
            return 0.0
        import torchvision.transforms.functional as TF
        img_t = TF.to_tensor(pil_image).to(device)
        with torch.no_grad():
            out = owlv2_model([img_t])[0]
        labels, scores = out["labels"], out["scores"]
        keep = labels == cat_id
        return float(scores[keep].max().item()) if keep.any() else 0.0
    inputs = owlv2_processor(text=[[query_phrase]], images=pil_image,
                              return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = owlv2_model(**inputs)
    target_sizes = torch.tensor([pil_image.size[::-1]]).to(device)
    post_process = getattr(owlv2_processor, "post_process_grounded_object_detection", None) \
        or owlv2_processor.post_process_object_detection
    results = post_process(outputs=outputs, threshold=0.0, target_sizes=target_sizes)[0]
    scores = results["scores"]
    return float(scores.max().item()) if len(scores) else 0.0


def _clip_sim(text, image_feat, clip_model, tok_clip, device):
    tokens = tok_clip([text]).to(device)
    with torch.no_grad():
        feat = clip_model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return float((feat @ image_feat.T).item())


def score_pair_detector_polarity_reflection(cap_text, foil_text, image_feat, pil_image,
                                            clip_model, tok_clip, owlv2_model, owlv2_processor,
                                            device, tau_owl):
    cap_neg, foil_neg = has_negator(cap_text), has_negator(foil_text)
    if not ((cap_neg and not foil_neg) or (foil_neg and not cap_neg)):
        raw_cap = _clip_sim(cap_text, image_feat, clip_model, tok_clip, device)
        raw_foil = _clip_sim(foil_text, image_feat, clip_model, tok_clip, device)
        return raw_cap, raw_foil, "no_clean_pair", None

    qp_cap, qp_foil = extract_query_phrase(cap_text), extract_query_phrase(foil_text)
    d_by_phrase = {}
    for qp in (qp_cap, qp_foil):
        if qp is not None and qp not in d_by_phrase:
            d_by_phrase[qp] = open_vocab_confidence(
                pil_image, qp, owlv2_model, owlv2_processor, device)

    def side_score(text, qp):
        if qp is None:
            return _clip_sim(text, image_feat, clip_model, tok_clip, device), None
        d = d_by_phrase[qp]
        z = d - tau_owl
        return (-z if has_negator(text) else z), d

    final_cap, d_cap = side_score(cap_text, qp_cap)
    final_foil, d_foil = side_score(foil_text, qp_foil)
    case = "detector_polarity_reflected" if (qp_cap and qp_foil) else \
           ("no_query_phrase" if not qp_cap and not qp_foil else "partial_query_phrase")
    return final_cap, final_foil, case, (d_cap if d_cap is not None else d_foil)


def latency_stats(latencies_s):
    arr = np.array(latencies_s) * 1000.0
    if arr.size == 0:
        return {"n": 0, "mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0, "total_s": 0.0}
    return {"n": len(arr), "mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
            "p90_ms": float(np.percentile(arr, 90)), "total_s": float(arr.sum() / 1000.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valse-json", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--min-mturk-agreement", type=int, default=2)
    ap.add_argument("--tau-owl", type=float, default=0.12,
                     help="Externally-calibrated (COCO ground truth, never VALSE) "
                          "detector threshold. Default is OWLv2's calibrated value -- "
                          "recalibrate per backend before using a non-OWLv2 --owlv2-model.")
    ap.add_argument("--owlv2-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--out-dir", default="./outputs_valse_final")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    clip_model = clip_model.eval().to(device)
    tok_clip = open_clip.get_tokenizer(CLIP_MODEL)

    data = json.load(open(args.valse_json))
    entries = list(data.values()) if isinstance(data, dict) else data

    n_skipped_agreement = n_skipped_image = n_skipped_phenomenon = 0
    cache = []
    for e in tqdm(entries, desc="loading + filtering"):
        if e.get(PHENOMENON_KEY, PHENOMENON_VALUE) != PHENOMENON_VALUE:
            n_skipped_phenomenon += 1
            continue
        mturk = e.get(MTURK_KEY, {})
        if mturk and mturk.get(CAPTION_KEY, 3) < args.min_mturk_agreement:
            n_skipped_agreement += 1
            continue
        img_path = resolve_image_path(e, args.image_root)
        if img_path is None:
            n_skipped_image += 1
            continue
        cache.append((e, img_path))
    print(f"Entries in file: {len(entries)}  |  skipped phenomenon={n_skipped_phenomenon} "
          f"mturk_agreement={n_skipped_agreement} image_not_found={n_skipped_image}  |  "
          f"usable: {len(cache)}")
    if not cache:
        raise SystemExit("No entries survived filtering -- see skip counts above.")

    # ---- BASELINE: plain CLIP, no correction at all ----
    print("\n[1/2] Baseline: plain CLIP (no correction)")
    n_correct_base = 0
    lat_base = []
    def score_baseline(e, pil_img):
        img = preprocess(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            image_feat = clip_model.encode_image(img)
            image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
        cap_score = _clip_sim(e[CAPTION_KEY], image_feat, clip_model, tok_clip, device)
        foil_score = _clip_sim(e[FOIL_KEY], image_feat, clip_model, tok_clip, device)
        return cap_score, foil_score

    # Warm-up (not recorded): first-call CUDA/cuDNN initialisation would
    # otherwise land in the first timed query.
    for e, img_path in cache[:5]:
        score_baseline(e, Image.open(img_path).convert("RGB"))
    for e, img_path in tqdm(cache, desc="baseline: scoring"):
        pil_img = Image.open(img_path).convert("RGB")  # disk I/O excluded from the timer
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = preprocess(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            image_feat = clip_model.encode_image(img)
            image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
        cap_score = _clip_sim(e[CAPTION_KEY], image_feat, clip_model, tok_clip, device)
        foil_score = _clip_sim(e[FOIL_KEY], image_feat, clip_model, tok_clip, device)
        if device == "cuda":
            torch.cuda.synchronize()
        lat_base.append(time.perf_counter() - t0)
        n_correct_base += int(cap_score > foil_score)
    acc_base = 100 * n_correct_base / len(cache)
    lat_base_stats = latency_stats(lat_base)

    # ---- FIX: detector-threshold mirror reflection ----
    print(f"\n[2/2] Fix: detector-threshold mirror reflection (tau_owl={args.tau_owl:g}, "
          f"model={args.owlv2_model})")
    owlv2_model, owlv2_processor = load_open_vocab_detector(device, args.owlv2_model)
    n_correct_fix = 0
    lat_fix = []
    for e, img_path in cache[:5]:  # warm-up, not recorded
        _pil = Image.open(img_path).convert("RGB")
        with torch.no_grad():
            _f = clip_model.encode_image(preprocess(_pil).unsqueeze(0).to(device))
            _f = _f / _f.norm(dim=-1, keepdim=True)
        score_pair_detector_polarity_reflection(
            e[CAPTION_KEY], e[FOIL_KEY], _f, _pil, clip_model, tok_clip,
            owlv2_model, owlv2_processor, device, args.tau_owl)
    for e, img_path in tqdm(cache, desc="fix: scoring"):
        pil_img = Image.open(img_path).convert("RGB")  # disk I/O excluded from the timer
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = preprocess(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            image_feat = clip_model.encode_image(img)
            image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
        final_cap, final_foil, case, d = score_pair_detector_polarity_reflection(
            e[CAPTION_KEY], e[FOIL_KEY], image_feat, pil_img, clip_model, tok_clip,
            owlv2_model, owlv2_processor, device, args.tau_owl)
        if device == "cuda":
            torch.cuda.synchronize()
        lat_fix.append(time.perf_counter() - t0)
        n_correct_fix += int(final_cap > final_foil)
    acc_fix = 100 * n_correct_fix / len(cache)
    lat_fix_stats = latency_stats(lat_fix)

    print(f"\n{'='*80}\nBASELINE vs FIX, n={len(cache)}\n{'='*80}")
    print(f"  baseline (plain CLIP)              acc={acc_base:.2f}%  "
          f"latency={lat_base_stats['mean_ms']:.1f}ms/query")
    print(f"  fix (detector-threshold reflection) acc={acc_fix:.2f}%  "
          f"latency={lat_fix_stats['mean_ms']:.1f}ms/query")
    print(f"{'='*80}")

    pd.DataFrame([
        {"variant": "baseline", "accuracy": acc_base, "n": len(cache),
         "latency_ms_mean": lat_base_stats["mean_ms"], "latency_ms_median": lat_base_stats["median_ms"]},
        {"variant": "fix", "accuracy": acc_fix, "n": len(cache),
         "latency_ms_mean": lat_fix_stats["mean_ms"], "latency_ms_median": lat_fix_stats["median_ms"]},
    ]).to_csv(out / "valse_final_results.csv", index=False)
    print(f"Wrote {out}/valse_final_results.csv")


if __name__ == "__main__":
    main()
