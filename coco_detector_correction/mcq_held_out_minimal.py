"""
coco_detector_correction/mcq_held_out_minimal.py

Further simplification of mcq_held_out_final.py, motivated by what the
maximin selection kept telling us across every run in this line of work:

  - struct_pull picked 1.0 in literally every reported best/maximin config,
    COCO and VOC alike, across the whole conversation. It never behaved
    like a tuned scalar -- it behaved like a hard rule ("if the negated
    object doesn't match any sibling candidate's object, floor this
    candidate to s_min"). diagnose_struct_pull.py already confirmed
    fixing it to 1.0 costs ~2% and buys ~63%. So it's now a HARD RULE,
    not a swept hyperparameter.
  - obj_templates: COCO's maximin result picked obj_templates=1 -- a
    single template, no ensemble -- once category balance was enforced.
    So the object-presence phrase is now FIXED at one template, not swept.

Net effect: pure_negative goes from 2 swept params to 0, matching
positive_only's 0. The ENTIRE pipeline now has only 3 swept
hyperparameters, all in the hybrid branch: `a`, `tau`, `lam`.

  positive_only  -> plain CLIP score. 0 parameters.
  hybrid         -> decomposer a-ensemble (a-list) + detector penalty
                    (tau, lam). 3 parameters: a, tau, lam.
  pure_negative  -> mirror reflection with ONE fixed template phrase,
                    floored to s_min for different_obj rows (hard rule,
                    not tuned). 0 parameters.

This also shrinks the grid from 5600 combos (4x8x7x5x5) to 224
(4x8x7) -- directly addressing the concern that arg-maxing over 5600
combos on ~600 validation questions risks fitting validation noise
rather than a real signal.

Selection: the grid still tracks TWO configs, both chosen from VAL only:
  A) overall-best -- maximizes plain overall val_acc
  B) maximin       -- maximizes min(hybrid_acc, positive_acc, negative_acc)
                      on val, so the average can't hide one category
                      being sacrificed for another
Both are printed with full per-category val AND test breakdowns.

Usage:
  python mcq_held_out_minimal.py \\
      --mcq-csv ../retrieval/COCO-MCQ.csv \\
      --image-root ~/Desktop/neat/neat_c/NEAT/raw_data/images/val2017 \\
      --split-json ./coco_mcq_split_10pct.json \\
      --decomposer-model ../decomposer/deberta-decomposer-2 \\
      --decomposer-dir ../decomposer \\
      --clip-pretrained openai \\
      --a-list 2 4 6 8 \\
      --tau 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 \\
      --lam 0.001 0.005 0.01 0.02 0.05 0.1 0.2
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_resnet50_fpn_v2)
from tqdm import tqdm

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
A_TEMPLATES = ["{}", "a photo of {}", "a picture showing {}", "an image of {}"]
A_TEMPLATES_EXT = A_TEMPLATES + [
    "a photograph of {}", "a scene showing {}",
    "a cropped photo of {}", "a snapshot of {}",
]
OBJ_TEMPLATES = [
    "a photo of a {}",
    "a {}",
    "this image contains a {}",
    "a picture of a {}",
    "an image with a {}",
    "a close-up of a {}",
]
CAPTION_COLS = ["caption_0", "caption_1", "caption_2", "caption_3"]
CATEGORIES = ["hybrid", "positive", "negative"]  # dataset-provided ground-truth answer type

NEGATORS = {
    "no", "not", "none", "nobody", "nothing", "never", "without", "nowhere",
    "neither", "nor", "lack", "lacks", "lacked", "lacking", "absent",
    "absence", "devoid", "empty", "missing", "misses", "noone",
    "hasn't", "haven't", "hadn't", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "weren't",
    "can't", "cannot", "won't", "wouldn't", "couldn't", "shouldn't", "mustn't",
}

POST_NEG_RE = re.compile(
    r"\b(is|are|was|were)\s+(not|absent|nowhere|never|lacking|missing|neither|nor)\b",
    re.IGNORECASE)
CLAUSE_BOUNDARY_RE = re.compile(
    r"[,;]|\band\b|\bbut\b|\bwhile\b|\bwhereas\b|\balthough\b|\bhowever\b|"
    r"\byet\b|\bso\b|\bfor\b",
    re.IGNORECASE)
FREE_SUFFIX_RE = re.compile(r"\b[a-z]+-free\b", re.IGNORECASE)


def is_post_negator_pure_negation(caption):
    m = POST_NEG_RE.search(caption)
    if not m:
        return False
    return not CLAUSE_BOUNDARY_RE.search(caption[:m.start()])


def is_free_suffix_negation(caption):
    return bool(FREE_SUFFIX_RE.search(caption))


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

VOC_ALIASES = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "tvmonitor": "tv",
    "television": "tv",
}
COCO_OBJECTS = sorted(set(NAME_TO_ID) | set(VOC_ALIASES), key=len, reverse=True)


# ---------------------------------------------------------------------------
# negator / object matching
# ---------------------------------------------------------------------------

def words(s):
    return {w.lower() for w in re.findall(r"[a-zA-Z']+", str(s))}


def _words_list(s):
    return re.findall(r"[a-z']+", str(s).lower())


def has_negator(caption):
    return bool(set(_words_list(caption)) & NEGATORS)


def mentions(text, obj):
    toks = words(text)
    head_words = re.findall(r"[a-z]+", obj.lower())
    if not head_words:
        return False
    head = head_words[-1]
    return head in toks or head.rstrip("s") in toks or head + "s" in toks


def find_object_in_text(text, vocab=COCO_OBJECTS):
    if not text:
        return None
    matches = [o for o in vocab if mentions(text, o)]
    if not matches:
        return None
    best = max(matches, key=len)
    return VOC_ALIASES.get(best, best)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve(rel, root):
    base = os.path.basename(rel)
    for c in (rel, os.path.join(root, rel), os.path.join(root, base),
              os.path.join(root, "val2017", base),
              os.path.join(root, "JPEGImages", base)):
        if os.path.isfile(c):
            return c
    return os.path.join(root, base)


# ---------------------------------------------------------------------------
# MCQ loading + decomposer classification
# ---------------------------------------------------------------------------

def load_mcq_rows(csv_path):
    df = pd.read_csv(csv_path)
    rows = []
    for ridx, r in df.iterrows():
        for cidx, col in enumerate(CAPTION_COLS):
            rows.append({
                "row_idx": ridx, "cap_idx": cidx, "caption": str(r[col]),
                "image_path": r["image_path"],
                "correct_answer": int(r["correct_answer"]),
                "correct_answer_template": r.get("correct_answer_template"),
            })
    return df, rows


def classify_and_decompose(rows, model, tok, device, decomposer_common,
                           postprocess, max_length, batch_size, min_words):
    for r in rows:
        r["caption_type"] = "positive_only"
        r["a_text"] = r["caption"]
        r["b_text"] = None

    rule_override_idx = set()
    n_rule_post_neg = n_rule_free = 0
    for i, r in enumerate(rows):
        cap = r["caption"]
        if is_free_suffix_negation(cap):
            r["caption_type"] = "pure_negative"
            r["a_text"], r["b_text"] = cap, cap
            rule_override_idx.add(i)
            n_rule_free += 1
        elif is_post_negator_pure_negation(cap):
            r["caption_type"] = "pure_negative"
            r["a_text"], r["b_text"] = cap, cap
            rule_override_idx.add(i)
            n_rule_post_neg += 1
    print(f"  rule-based overrides: {n_rule_post_neg} post-negator pure-negation, "
          f"{n_rule_free} '-free' suffix negation -> forced pure_negative, "
          f"skipping DeBERTa for these")

    idxs = [i for i, r in enumerate(rows)
            if i not in rule_override_idx and has_negator(r["caption"])]
    print(f"  {len(idxs)}/{len(rows)} remaining captions contain a negator "
          f"-> running through DeBERTa")

    n_degenerate = n_hybrid = n_pure_neg = 0
    for i in range(0, len(idxs), batch_size):
        chunk_idx = idxs[i:i + batch_size]
        caps = [rows[k]["caption"] for k in chunk_idx]
        enc = tok(caps, return_offsets_mapping=True, truncation=True,
                  max_length=max_length, padding=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")
        mask = enc["attention_mask"]
        with torch.no_grad():
            out = model(**{k: v.to(device) for k, v in enc.items()})
        sl = out.start_logits.float().cpu().numpy()
        el = out.end_logits.float().cpu().numpy()
        pad = mask.numpy() == 0
        sl[pad] = -1e9
        el[pad] = -1e9

        for j, k in enumerate(chunk_idx):
            r = rows[k]
            cap = r["caption"]
            o = [tuple(x) for x in offs[j].tolist()]
            sp, ep = decomposer_common.decode_span(sl[j], el[j])
            if o[sp] == (0, 0) or o[ep] == (0, 0):
                n_degenerate += 1
                continue

            s, e = o[sp][0], o[ep][1]
            a_text = postprocess.to_a_text(cap, s, e)
            bs, be = postprocess.snap_to_words(cap, s, e)
            b_text = cap[bs:be]

            if len(a_text.split()) < min_words:
                r["caption_type"] = "pure_negative"
                r["a_text"] = a_text
                r["b_text"] = b_text
                n_pure_neg += 1
            else:
                r["caption_type"] = "hybrid"
                r["a_text"] = a_text
                r["b_text"] = b_text
                n_hybrid += 1

    n_pos = len(rows) - n_hybrid - n_pure_neg
    print(f"  caption_type counts: positive_only={n_pos}  hybrid={n_hybrid}  "
          f"pure_negative={n_pure_neg}  (of which degenerate={n_degenerate})")
    return rows


# ---------------------------------------------------------------------------
# CLIP encoding
# ---------------------------------------------------------------------------

def _wrap(text, tmpl):
    if tmpl == "{}":
        return text
    t = str(text).strip().rstrip(".")
    if not t:
        return t
    first = t.split()[0]
    acronym = first not in ("A", "An", "I") and (
        first.isupper() or (len(first) > 1 and first[1:].lower() != first[1:]))
    if not acronym:
        t = t[0].lower() + t[1:]
    return tmpl.format(t)


def _norm(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def encode_texts(texts, model, tok, device, batch_size=256):
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="  text", leave=False):
            batch = [str(t) if t else "." for t in texts[i:i + batch_size]]
            out.append(_norm(model.encode_text(tok(batch).to(device)).float()).cpu())
    return torch.cat(out)


def encode_ensemble(texts, model, tok, device, templates):
    if not texts:
        return torch.zeros(0, 512)
    acc = None
    for tmpl in templates:
        v = encode_texts([_wrap(t, tmpl) for t in texts], model, tok, device)
        acc = v if acc is None else acc + v
    return _norm(acc / len(templates))


class ImageEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.clip_model = m

    def forward(self, px):
        return self.clip_model.encode_image(px)


def encode_images_clip(paths, enc, prep, device, bs=64):
    chunks, dim = [], None
    with torch.no_grad():
        for i in tqdm(range(0, len(paths), bs), desc="  clip image"):
            batch = paths[i:i + bs]
            ts, ok = [], []
            for j, p in enumerate(batch):
                try:
                    ts.append(prep(Image.open(p).convert("RGB")))
                    ok.append(j)
                except Exception as e:
                    print(f"    [WARN] {p}: {e}")
            if ts:
                emb = _norm(enc(torch.stack(ts).to(device)).float()).cpu()
                dim = emb.shape[1]
            out = torch.zeros(len(batch), dim or 1)
            for k, j in enumerate(ok):
                out[j] = emb[k]
            chunks.append(out)
    return torch.cat(chunks)


def run_detector(paths, device, arch, score_floor, batch_size=8):
    if arch == "resnet50":
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    else:
        model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
    model.eval().to(device)
    n_classes = len(COCO_INSTANCE_CATEGORY_NAMES)
    conf = torch.zeros(len(paths), n_classes)
    with torch.no_grad():
        for i in tqdm(range(0, len(paths), batch_size), desc="  detector"):
            batch_paths = paths[i:i + batch_size]
            imgs = []
            for p in batch_paths:
                try:
                    imgs.append(TF.to_tensor(Image.open(p).convert("RGB")).to(device))
                except Exception as e:
                    print(f"    [WARN] {p}: {e}")
                    imgs.append(torch.zeros(3, 32, 32, device=device))
            outputs = model(imgs)
            for j, out in enumerate(outputs):
                labels, scores = out["labels"].cpu(), out["scores"].cpu()
                keep = scores > score_floor
                for lbl, sc in zip(labels[keep].tolist(), scores[keep].tolist()):
                    if sc > conf[i + j, lbl]:
                        conf[i + j, lbl] = sc
    return conf


def run_detector_owlvit(paths, device, score_floor, model_name="google/owlvit-base-patch32"):
    """OWL-ViT-based drop-in replacement for run_detector() (see chat):
    produces the SAME [len(paths), n_classes] confidence matrix shape --
    one column per COCO_INSTANCE_CATEGORY_NAMES index, background/N/A
    columns left at 0 -- but sourced from an OPEN-VOCABULARY detector
    instead of the closed-set Faster R-CNN run_detector() uses. All real
    COCO category names are queried as ONE batched multi-text-query input
    per image (OWL-ViT's HF API accepts a list of text queries per image
    in a single forward call), so this is still one detector call per
    image, not one call per (image, category) pair -- matching Faster
    R-CNN's "all classes in one pass" cost profile closely enough to
    reuse the exact same downstream caching convention
    (detector_conf_{arch}_{dkey}.pt), just keyed by --detector=owlvit
    instead of resnet50/mobilenet."""
    from transformers import OwlViTForObjectDetection, OwlViTProcessor
    processor = OwlViTProcessor.from_pretrained(model_name)
    model = OwlViTForObjectDetection.from_pretrained(model_name).eval().to(device)

    real_names = [n for n in COCO_INSTANCE_CATEGORY_NAMES if n not in ("__background__", "N/A")]
    col_of = [NAME_TO_ID[n.lower()] for n in real_names]  # position in real_names -> output column

    n_classes = len(COCO_INSTANCE_CATEGORY_NAMES)
    conf = torch.zeros(len(paths), n_classes)
    post_process = None
    with torch.no_grad():
        for i, p in enumerate(tqdm(paths, desc="  owlvit detector")):
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"    [WARN] {p}: {e}")
                continue
            inputs = processor(text=[real_names], images=img, return_tensors="pt").to(device)
            outputs = model(**inputs)
            target_sizes = torch.tensor([img.size[::-1]]).to(device)
            if post_process is None:
                # Method name differs across transformers versions (same
                # dispatch already used in valse_existence_eval.py's
                # open_vocab_confidence).
                post_process = getattr(processor, "post_process_grounded_object_detection", None) \
                    or processor.post_process_object_detection
            results = post_process(outputs=outputs, threshold=0.0, target_sizes=target_sizes)[0]
            labels, scores = results["labels"].cpu(), results["scores"].cpu()
            keep = scores > score_floor
            for lbl, sc in zip(labels[keep].tolist(), scores[keep].tolist()):
                col = col_of[lbl]
                if sc > conf[i, col]:
                    conf[i, col] = sc
    return conf


def group_accuracy(scores, rows, group_mask, n):
    cat_correct = {cat: 0 for cat in CATEGORIES}
    cat_total = {cat: 0 for cat in CATEGORIES}
    correct = total = 0
    for q, grp in enumerate(range(0, n, 4)):
        if not group_mask[q]:
            continue
        group_sims = scores[grp:grp + 4]
        pred = int(torch.argmax(group_sims))
        is_correct = pred == rows[grp]["correct_answer"]
        correct += is_correct
        total += 1
        template = str(rows[grp]["correct_answer_template"]).strip().lower()
        if template in cat_correct:
            cat_total[template] += 1
            cat_correct[template] += is_correct
    acc = correct / total * 100 if total else float("nan")
    cat_acc = {c: (cat_correct[c] / cat_total[c] * 100 if cat_total[c] else float("nan"))
              for c in CATEGORIES}
    return acc, cat_acc, cat_total


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq-csv", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--decomposer-model", required=True)
    ap.add_argument("--decomposer-dir", default="../decomposer")
    ap.add_argument("--clip-model", default=CLIP_MODEL)
    ap.add_argument("--clip-pretrained", default=CLIP_PRETRAINED)
    ap.add_argument("--a-list", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--tau", type=float, nargs="+",
                    default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument("--lam", type=float, nargs="+",
                    default=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--detector", choices=["resnet50", "mobilenet"], default="resnet50")
    ap.add_argument("--det-score-floor", type=float, default=0.1)
    ap.add_argument("--s-min", type=float, default=None)
    ap.add_argument("--s-max", type=float, default=None)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--image-batch-size", type=int, default=64)
    ap.add_argument("--cache-dir", default="./cache_detector")
    ap.add_argument("--out-dir", default="./outputs_mcq_held_out_final")
    args = ap.parse_args()

    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    cache, out = Path(args.cache_dir), Path(args.out_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    with open(args.split_json) as f:
        split = json.load(f)
    split_csv_base = os.path.basename(split["mcq_csv"])
    query_csv_base = os.path.basename(args.mcq_csv)
    if split_csv_base != query_csv_base:
        raise SystemExit(f"--split-json was built from {split_csv_base!r} but "
                          f"--mcq-csv is {query_csv_base!r} -- these must match")
    val_row_idx = set(split["val_row_idx"])
    print(f"Loaded split: {len(val_row_idx)} val questions / "
          f"{split['n_questions']} total (from {args.split_json})")

    decomposer_common = load_module(
        "decomposer_common", os.path.join(args.decomposer_dir, "common.py"))
    postprocess = load_module(
        "postprocess", os.path.join(args.decomposer_dir, "postprocess.py"))

    print("Loading MCQ CSV")
    df, rows = load_mcq_rows(args.mcq_csv)
    n = len(rows)
    print(f"  {len(df)} images x 4 captions = {n} rows")

    val_group_mask = np.array([q in val_row_idx for q in range(len(df))])
    test_group_mask = ~val_group_mask
    print(f"  {int(val_group_mask.sum())} val questions, "
          f"{int(test_group_mask.sum())} test questions")

    print("\nLoading DeBERTa decomposer")
    deb_dir = os.path.abspath(args.decomposer_model)
    if not os.path.isdir(deb_dir):
        raise SystemExit(f"--decomposer-model not a directory: {deb_dir}")
    deb_tok = AutoTokenizer.from_pretrained(deb_dir)
    deb_model = AutoModelForQuestionAnswering.from_pretrained(deb_dir).eval().to(device)

    print("\nClassifying + decomposing captions")
    rows = classify_and_decompose(rows, deb_model, deb_tok, device,
                                  decomposer_common, postprocess,
                                  args.max_length, args.batch_size, args.min_words)
    del deb_model, deb_tok
    if device == "cuda":
        torch.cuda.empty_cache()

    for r in rows:
        r["class_idx"] = -1
        r["neg_object"] = None
        r["pos_object"] = None
        if r["caption_type"] == "hybrid":
            obj = find_object_in_text(r["b_text"])
            r["neg_object"] = obj
            if obj is not None:
                r["class_idx"] = NAME_TO_ID[obj]
        elif r["caption_type"] == "pure_negative":
            r["neg_object"] = find_object_in_text(r["caption"])
        else:
            r["pos_object"] = find_object_in_text(r["caption"])

    hyb_idx = [i for i, r in enumerate(rows) if r["caption_type"] == "hybrid"]
    pureneg_idx = [i for i, r in enumerate(rows) if r["caption_type"] == "pure_negative"]
    pos_idx = [i for i, r in enumerate(rows) if r["caption_type"] == "positive_only"]
    print(f"  hybrid: {sum(1 for i in hyb_idx if rows[i]['class_idx'] >= 0)}/{len(hyb_idx)} "
          f"resolved to a detector class (via b_text)")
    print(f"  pure_negative: {sum(1 for i in pureneg_idx if rows[i]['neg_object'])}/"
          f"{len(pureneg_idx)} resolved to an object (via full caption)")

    n_diff = n_same = n_unk = 0
    is_diff_all = torch.zeros(n, dtype=torch.bool)
    for ridx in range(len(df)):
        group = rows[ridx * 4:ridx * 4 + 4]
        pos_objs = [r["pos_object"] for r in group
                    if r["caption_type"] == "positive_only" and r["pos_object"]]
        for k, r in enumerate(group):
            if r["caption_type"] != "pure_negative":
                continue
            i = ridx * 4 + k
            neg_obj = r["neg_object"]
            if not neg_obj or not pos_objs:
                is_diff_all[i] = True
                n_unk += 1
            elif neg_obj in pos_objs:
                is_diff_all[i] = False
                n_same += 1
            else:
                is_diff_all[i] = True
                n_diff += 1
    print(f"  pure_negative structure: different_obj={n_diff}  same_obj={n_same}  "
          f"unknown={n_unk}")

    print(f"\nLoading CLIP ({args.clip_model}, {args.clip_pretrained})")
    clip_model, _, prep = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained)
    clip_tok = open_clip.get_tokenizer(args.clip_model)
    clip_model.eval().to(device)
    for p in clip_model.parameters():
        p.requires_grad = False

    enc = ImageEncoder(clip_model)
    ngpu = torch.cuda.device_count()
    if ngpu > 1:
        enc = nn.DataParallel(enc)
        print(f"DataParallel across {ngpu} GPUs")
    enc.eval()

    uniq_paths = sorted(df["image_path"].unique())
    ipaths = [resolve(p, args.image_root) for p in uniq_paths]
    path_to_iidx = {p: i for i, p in enumerate(uniq_paths)}
    row_img_idx = torch.tensor([path_to_iidx[r["image_path"]] for r in rows])

    ikey = hashlib.sha1(
        f"{args.clip_model}|{args.clip_pretrained}|{len(ipaths)}|"
        f"{ipaths[0]}|{ipaths[-1]}".encode()).hexdigest()[:12]
    ic = cache / f"clip_image_{ikey}.pt"
    if ic.exists():
        print(f"Loading cached CLIP image embeddings {ic}")
        img_embs = torch.load(ic, weights_only=True)
    else:
        print(f"Encoding {len(ipaths)} unique images with CLIP")
        img_embs = encode_images_clip(ipaths, enc, prep, device, args.image_batch_size)
        torch.save(img_embs, ic)

    dkey = hashlib.sha1(
        f"{len(ipaths)}|{ipaths[0]}|{ipaths[-1]}".encode()).hexdigest()[:12]
    dc = cache / f"detector_conf_{args.detector}_{dkey}.pt"
    if dc.exists():
        print(f"Loading cached detector confidence matrix {dc}")
        det_conf = torch.load(dc, weights_only=True)
    else:
        print(f"Running {args.detector} detector over {len(ipaths)} images")
        det_conf = run_detector(ipaths, device, args.detector, args.det_score_floor)
        torch.save(det_conf, dc)

    img_for_row = img_embs[row_img_idx]

    scores_final = torch.zeros(n)
    if pos_idx:
        print(f"\nEncoding {len(pos_idx)} positive_only captions (raw)")
        pos_vals = encode_texts([rows[i]["caption"] for i in pos_idx], clip_model, clip_tok, device)
        scores_final[pos_idx] = (pos_vals * img_for_row[pos_idx]).sum(-1)

    n_pn = len(pureneg_idx)
    if pureneg_idx:
        pureneg_q = np.array([i // 4 for i in pureneg_idx])
        pureneg_is_val = torch.from_numpy(val_group_mask[pureneg_q])
        n_pn_val = int(pureneg_is_val.sum())
        if n_pn_val < 10:
            raise SystemExit(f"only {n_pn_val} pure_negative rows in the validation "
                              f"split -- too few to calibrate s_min/s_max from")
        is_diff = is_diff_all[pureneg_idx]

        # obj_templates fixed at 1 (single phrase, no ensemble) -- data-driven
        # per COCO's maximin result; struct_pull fixed at 1.0 (hard floor rule)
        # -- both are HARD RULES now, not swept hyperparameters.
        use_tmpls = OBJ_TEMPLATES[:1]
        neg_texts = []
        for i in pureneg_idx:
            obj = rows[i]["neg_object"]
            if obj:
                neg_texts.append(use_tmpls[0].format(obj))
            else:
                neg_texts.append(rows[i]["b_text"] or rows[i]["caption"])

        print(f"  [obj_templates=1, fixed] encoding object texts for {n_pn} pure_negative")
        vals = encode_texts(neg_texts, clip_model, clip_tok, device)
        img_for_pure = img_embs[row_img_idx[pureneg_idx]]
        s_obj_pure = (vals * img_for_pure).sum(-1)

        s_obj_val = s_obj_pure[pureneg_is_val]
        emp_min = float(torch.quantile(s_obj_val, 0.02))
        emp_max = float(torch.quantile(s_obj_val, 0.98))
        s_min = args.s_min if args.s_min is not None else emp_min
        s_max = args.s_max if args.s_max is not None else emp_max
        if s_min >= s_max:
            raise SystemExit(f"s_min ({s_min}) must be < s_max ({s_max})")
        c = 0.5 * (s_min + s_max)
        print(f"    s_obj range (2nd/98th, VAL-ONLY, n={n_pn_val}): "
              f"[{emp_min:.4f}, {emp_max:.4f}]  bounds: s_min={s_min:.4f} "
              f"s_max={s_max:.4f} c={c:.4f}")

        # -- the entire pure_negative mechanism: a plain mirror reflection,
        # then a hard floor to s_min for different_obj rows. No asymmetry,
        # no gate, no tuning. --
        s_final_base = (2 * c - s_obj_pure).clamp(s_min, s_max)
        pn_scores = torch.where(is_diff, torch.full_like(s_final_base, s_min), s_final_base)

    hyb_class_idx = torch.tensor([rows[i]["class_idx"] for i in hyb_idx], dtype=torch.long)
    hyb_img_idx = row_img_idx[hyb_idx]
    a_texts = [rows[i]["a_text"] for i in hyb_idx]

    def flagged_mask(class_idx, img_idx, tau):
        f = torch.zeros(len(class_idx), dtype=torch.bool)
        has_c = class_idx >= 0
        if has_c.any():
            sel = has_c.nonzero(as_tuple=True)[0]
            f[sel] = det_conf[img_idx[sel], class_idx[sel]] > tau
        return f

    print(f"\nPrecomputing hybrid detector-flagged masks for {len(args.tau)} tau value(s)")
    hyb_flagged_by_tau = {tau: flagged_mask(hyb_class_idx, hyb_img_idx, tau) for tau in args.tau}

    n_combos = len(args.a_list) * len(args.tau) * len(args.lam)
    print(f"\nGrid search on VALIDATION split only: {n_combos} combos "
          f"({len(args.a_list)} a x {len(args.tau)} tau x {len(args.lam)} lam) -- "
          f"pure_negative is parameter-free (obj_templates=1, struct_pull=1 both fixed)")

    sweep_rows = []
    best_box = [None]      # selection A: max overall val_acc
    maximin_box = [None]   # selection B: max of min(per-category val_acc)

    def maybe_update(container, rec, compare_metric, scores_arr2):
        if container[0] is not None and compare_metric <= container[0]["_compare_metric"]:
            return
        test_acc, test_cat_acc, test_cat_n = group_accuracy(
            scores_arr2, rows, test_group_mask, n)
        entry = dict(rec)
        entry["_compare_metric"] = compare_metric
        entry["test_acc"] = test_acc
        for c_ in CATEGORIES:
            entry[f"test_{c_}_acc"] = test_cat_acc[c_]
            entry[f"test_{c_}_n"] = test_cat_n[c_]
        container[0] = entry

    for a_count in args.a_list:
        a_tmpls = A_TEMPLATES_EXT[:max(1, a_count)]
        eA = encode_ensemble(a_texts, clip_model, clip_tok, device, a_tmpls)
        hyb_sims_base = ((eA * img_for_row[hyb_idx]).sum(-1)
                         if hyb_idx else torch.zeros(0))

        for tau in args.tau:
            hyb_flag_f = hyb_flagged_by_tau[tau].float()
            for lam in args.lam:
                scores_arr2 = scores_final.clone()
                if hyb_idx:
                    scores_arr2[hyb_idx] = hyb_sims_base - lam * hyb_flag_f
                if pureneg_idx:
                    scores_arr2[pureneg_idx] = pn_scores

                val_acc, val_cat_acc, val_cat_n = group_accuracy(
                    scores_arr2, rows, val_group_mask, n)
                val_maximin = min(val_cat_acc[cc] for cc in CATEGORIES)
                rec = {"a": a_count, "tau": tau, "lam": lam,
                       "val_acc": val_acc, "val_maximin": val_maximin}
                for c_ in CATEGORIES:
                    rec[f"val_{c_}_acc"] = val_cat_acc[c_]
                    rec[f"val_{c_}_n"] = val_cat_n[c_]
                sweep_rows.append(rec)
                maybe_update(best_box, rec, val_acc, scores_arr2)
                maybe_update(maximin_box, rec, val_maximin, scores_arr2)

        bb = best_box[0]
        mm = maximin_box[0]
        print(f"  a={a_count:>2}  best-overall-so-far: tau={bb['tau']:g} lam={bb['lam']:g} "
              f"val_acc={bb['val_acc']:.3f}%   |   "
              f"best-maximin-so-far: tau={mm['tau']:g} lam={mm['lam']:g} "
              f"val_maximin={mm['val_maximin']:.3f}%")

    best = best_box[0]
    best_mm = maximin_box[0]
    sdf = pd.DataFrame(sweep_rows)
    sdf.to_csv(out / "mcq_held_out_minimal_val_grid.csv", index=False)

    # additive only -- lets a k-fold driver read the two selected configs'
    # val+test results directly instead of scraping stdout; does not change
    # any selection/reporting logic above.
    with open(out / "mcq_held_out_minimal_summary.json", "w") as f:
        json.dump({"overall_best": {k: v for k, v in best.items() if k != "_compare_metric"},
                   "maximin": {k: v for k, v in best_mm.items() if k != "_compare_metric"},
                   "split_json": args.split_json}, f, indent=2)

    def _report(label, rec):
        print(f"\n[{label}]")
        print(f"Selected: a={int(rec['a'])} tau={rec['tau']:g} lam={rec['lam']:g}  "
              f"(pure_negative is parameter-free: obj_templates=1, struct_pull=1, both fixed)")
        print(f"  val_acc     = {rec['val_acc']:.3f}%   "
              f"(hybrid={rec['val_hybrid_acc']:.3f}%  "
              f"positive={rec['val_positive_acc']:.3f}%  "
              f"negative={rec['val_negative_acc']:.3f}%)")
        print(f"  val_maximin = {rec['val_maximin']:.3f}%")
        print(f"  TEST_acc    = {rec['test_acc']:.3f}%   "
              f"(hybrid={rec['test_hybrid_acc']:.3f}%  "
              f"positive={rec['test_positive_acc']:.3f}%  "
              f"negative={rec['test_negative_acc']:.3f}%)")

    print("\n" + "=" * 90)
    print("HONEST RESULT: positive_only=plain CLIP (0 params), "
          "hybrid=a-ensemble+detector (a,tau,lam), "
          "pure_negative=mirror reflection+hard floor (0 params, no sweep)")
    print("Two selection criteria are reported side by side, both chosen on VAL only:")
    print("  A) overall-best  -- maximizes plain overall val_acc (can let one category")
    print("     subsidize another if the average still goes up)")
    print("  B) maximin       -- maximizes min(hybrid_acc, positive_acc, negative_acc)")
    print("     on val, so no single category can be sacrificed for the average")
    print("=" * 90)
    _report("A) overall-best", best)
    _report("B) maximin", best_mm)
    same = (best["a"], best["tau"], best["lam"]) == (best_mm["a"], best_mm["tau"], best_mm["lam"])
    print("\n" + ("NOTE: both criteria picked the SAME config -- no category tradeoff here."
                  if same else
                  "NOTE: the two criteria picked DIFFERENT configs -- overall-best is "
                  "trading category balance for average accuracy. Compare the per-category "
                  "breakdowns above before deciding which one to report."))
    print("=" * 90)
    print(f"\nWrote {out}/mcq_held_out_minimal_val_grid.csv ({len(sdf)} rows)")


if __name__ == "__main__":
    main()
