"""
final_results/negrefcocog/negrefcocog_final.py

FINAL NegRefCOCOg script (session summary, see chat): one run reports
BASELINE (plain CLIP, no correction) vs FIX (fully_automatic_c1) side by
side, with latency for both. Self-contained -- reads ONLY NegRefCOCOg.json,
no pre-built/hand-verified annotation file, no decomposer, no other
project .py file imported.

RESULT THIS SESSION (best on record for this benchmark): baseline 59.5%
-> fix 66.82% (294/440), beating PeakPatch's reported 64.3%.

Confirmed this session that the decomposer does NOT help here (see chat,
negrefcocog_decomposer_check.py): NegRefCOCOg's referring expressions are
predominantly action/attribute/relation negations, not bare object
negations, and the decomposer -- built/validated on MCQ/VALSE's object-
existence style -- returned no usable split on 28% (115/409) of these
phrases and a wrong split on many others. This script's own rule-based
parser handles that style natively instead.

`core` and `counterfactual` are derived on the fly, per entry, straight
from the raw phrase, using pure regex/string rules -- no model, no human
review, no per-entry annotation of any kind. This also answers a
specific earlier question: how much of the ~65% hand-verified-parse
result came from hours of manual verification (242+110 hand-checked
core/violation pairs) vs. survives with ZERO human review at all? Answer:
none of it was needed -- this fully-automatic version slightly BEATS the
hand-verified one (66.82% vs 65.45%).

The attribute-word lexicon below is a general-purpose linguistic word
list (derived from OVAD's taxonomy), not an annotation of NegRefCOCOg's
440 entries, so inlining it doesn't violate the "no pre-built per-entry
annotation" constraint -- it's the same kind of fixed resource as, say,
a stopword list.

Same formula everywhere, no semantic routing, no detector:

    score(candidate) = sim_CLIP(core, candidate) - sim_CLIP(counterfactual, candidate)

Entries where the parser finds no negation at all (type == "NUMBERING")
fall back to plain CLIP on the raw phrase, the same convention used
everywhere else in this project for "nothing to correct".

Usage:
  python negrefcocog_final.py \\
      --ann-file NegRefCOCOg.json \\
      --image-root /path/to/train2014 \\
      --out-dir ./outputs
"""
import argparse
import json
import os
import re
import time

import numpy as np

# =============================================================================
# Inlined from negrefcocog_eval.py
# =============================================================================
TRIPLET_KEYS = {
    "text": "phrase",          # the negation-inclusive referring expression T
    "image": "image",          # already a full COCO filename
    "bbox_pos": "ref_bbox",    # [x, y, w, h] for P+
    "bbox_list": "bbox_list",  # all candidate boxes in the image; P- is derived below
}


def get_bbox_neg(entry):
    """P- is whichever box in bbox_list isn't ref_bbox (no standalone bbox_neg key)."""
    ref = entry[TRIPLET_KEYS["bbox_pos"]]
    candidates = [b for b in entry[TRIPLET_KEYS["bbox_list"]] if b != ref]
    return candidates[0] if candidates else ref


def crop_patch(img, bbox):
    x, y, w, h = bbox
    return img.crop((x, y, x + w, y + h))


NEGATOR_TOKEN_RE = re.compile(
    r"\b(no|not|without|never|lacking|missing|devoid|absent|nowhere|neither|nor)\b",
    re.IGNORECASE)

# Degree/frequency adverbs that commonly sit between the negator and the
# real target word ("not SO round", "not FULLY visible", "not CURRENTLY
# grazing") -- without skipping these, the heuristic stops at the adverb
# and never sees the actual attribute/action word one hop further out.
_ADVERB_SKIP_WORDS = {
    "so", "very", "quite", "really", "still", "always", "completely",
    "totally", "particularly", "especially", "clearly", "exactly",
    "almost", "nearly", "rather", "somewhat", "entirely", "fully",
    "currently", "presently", "truly", "genuinely",
}


def _first_content_word_after_negator(text):
    """Returns the first word after the negator that isn't a degree/
    frequency adverb (skipping a leading run of such adverbs), or None."""
    m = NEGATOR_TOKEN_RE.search(text)
    if not m:
        return None
    words_after = re.findall(r"[a-zA-Z]+", text[m.end():])
    for w in words_after:
        wl = w.lower()
        if wl in _ADVERB_SKIP_WORDS or (wl.endswith("ly") and len(wl) > 3):
            continue
        return wl
    return None


# Attribute-word lexicon (word -> attribute type), derived from OVAD's own
# taxonomy. A general-purpose linguistic word list, not a per-entry
# annotation of NegRefCOCOg. Only the type values are used by parse_phrase()
# below (to route ATTRIBUTE vs. ACTION/RELATION vs. EXIST_PART).
WORD_TO_TYPE = {
    "clean": "cleanliness", "neat": "cleanliness", "unclean": "cleanliness",
    "dirt": "cleanliness", "dirty": "cleanliness", "muddy": "cleanliness",
    "black": "color", "blue": "color", "brown": "color", "gray": "color",
    "green": "color", "orange": "color", "pink": "color", "red": "color",
    "tan": "color", "violet": "color", "white": "color", "yellow": "color",
    "dotted": "pattern", "speckled": "pattern", "spotted": "pattern",
    "floral": "pattern", "lettered": "pattern", "plaid": "pattern",
    "tartan": "pattern", "checkered": "pattern", "plain": "pattern",
    "striped": "pattern", "lined": "pattern", "pinstriped": "pattern",
    "tiled": "pattern",
    "multicolored": "color quantity", "colorful": "color quantity",
    "single-colored": "color quantity", "unicolored": "color quantity",
    "two-colored": "color quantity",
    "cooked": "cooked", "baked": "cooked", "warmed": "cooked", "raw": "cooked",
    "fresh": "cooked",
    "group": "group", "bunch": "group", "collection": "group",
    "single": "group", "one": "group", "individual": "group", "sole": "group",
    "bald": "length", "long": "length", "short": "length",
    "dark": "tone", "light": "tone", "bright": "tone",
    "curly": "type", "curled": "type", "straight": "type",
    "asphalt": "material", "cement": "material", "clay": "material",
    "concrete": "material", "stucco": "material", "ceramic": "material",
    "brick": "material", "porcelain": "material", "glass": "material",
    "leather": "material", "metal": "material", "metallic": "material",
    "aluminum": "material", "brass": "material", "copper-zinc": "material",
    "iron": "material", "stainless steel": "material", "steel": "material",
    "silver": "material", "paper": "material", "cardboard": "material",
    "polymers": "material", "plastic": "material", "rubber": "material",
    "styrofoam": "material", "polymer": "material", "stone": "material",
    "granite": "material", "cobblestone": "material", "gravel": "material",
    "marble": "material", "pebbled": "material", "rocky": "material",
    "sandy": "material", "textile": "material", "cloth": "material",
    "fabric": "material", "denim": "material", "cotton": "material",
    "jean": "material", "silk": "material", "plush": "material",
    "wood": "material", "wooden": "material", "bamboo": "material",
    "hardwood": "material",
    "opaque": "optical property", "reflective": "optical property",
    "transparent": "optical property", "translucent": "optical property",
    "messy": "order", "disordered": "order", "unordered": "order",
    "disorganized": "order", "unorganized": "order", "cluttered": "order",
    "untidy": "order", "ordered": "order", "arranged": "order",
    "organized": "order", "tidy": "order",
    "horizontal": "position", "lying": "position", "sitting": "position",
    "sit": "position", "vertical": "position", "upright": "position",
    "standing": "position",
    "big": "size", "large": "size", "giant": "size", "huge": "size",
    "small": "size", "little": "size", "tiny": "size",
    "closed": "state", "covered": "state", "cracked": "state",
    "dilapidated": "state", "ruined": "state", "broken": "state",
    "dry": "state", "empty": "state", "folded": "state", "bend": "state",
    "full": "state", "whole": "state", "off": "state", "on": "state",
    "open": "state", "piece": "state", "cut": "state", "wet": "state",
    "rough": "texture", "smooth": "texture", "sleek": "texture",
    "soft": "texture", "fluffy": "texture", "furry": "texture",
    "hairy": "texture",
}

# =============================================================================
# Inlined from build_negrefcocog_parse.py
# =============================================================================
CONTRACTION_NEG_RE = re.compile(r"\b(?:\w+n't|cannot)\b", re.IGNORECASE)
NUMBERING_RE = re.compile(r"\bno\s*\.?\s*\d", re.IGNORECASE)
CLAUSE_CUT_RE = re.compile(
    r"\s*(?:,|;|\band\b|\bbut\b|\bwhile\b|\bwhereas\b|\balthough\b|\bhowever\b|\byet\b)\s*",
    re.IGNORECASE)
DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "any", "some",
               "his", "her", "its", "their", "my", "our", "your"}
COPULA_AUX = {"is", "are", "was", "were", "be", "being", "been", "does", "do", "did",
              "has", "have", "had", "can", "could", "would", "will"}
PREPS = {"on", "in", "at", "near", "next", "under", "over", "behind", "beside", "by",
         "facing", "toward", "towards", "against", "inside", "outside", "above", "below",
         "between", "from", "into", "onto", "across", "along", "around", "of", "to"}
ENTITY_CUT = {"with", "that", "which", "who", "wearing", "holding", "in", "on", "at", "near",
              "next", "is", "are", "has", "having", "where", "whose", "for", "of", "by",
              "under", "over", "behind", "beside", "facing", "being", "to", "from", "between",
              "while"}
PARTITIVES = {"half", "piece", "slice", "part", "side", "top", "bottom", "front", "back", "end",
              "portion", "corner", "group", "bunch", "pair", "pieces", "slices", "one"}
HAVE_VERBS = {"have", "has", "having", "contain", "contains", "include", "includes"}
NP_STOP = PREPS | {"about", "that", "which", "who", "while", "whose"}
TRAILING_JUNK = {"that", "which", "who", "is", "are", "with", "and", "but", "having", "where",
                 "has", "the", "a", "an", "not", "on", "in", "at", "for", "of", "does", "do",
                 "did", "whose", "wearing", "holding", "carrying", "wears"}
COCO_MULTIWORD = {"teddy bear", "hot dog", "traffic light", "fire hydrant", "stop sign",
                  "parking meter", "baseball bat", "baseball glove", "tennis racket",
                  "wine glass", "dining table", "potted plant", "cell phone", "sports ball",
                  "hair drier"}
ADJ_TYPES = {"color", "pattern", "color quantity", "cooked", "length", "tone", "type",
             "material", "optical property", "order", "size", "texture", "cleanliness"}
PRONOUN_MAP = {"no one": "someone", "nobody": "someone", "nothing": "something",
               "noone": "someone"}
PRONOUN_TAIL = {"anyone": "someone", "anybody": "someone", "anything": "something",
                "someone": "someone", "something": "something", "everyone": "everyone"}


def article(word):
    return "an" if word[:1].lower() in "aeiou" else "a"


def with_article(noun_phrase):
    toks = noun_phrase.split()
    if not toks:
        return noun_phrase
    if toks[0].lower() in DETERMINERS:
        return noun_phrase
    return f"{article(toks[0])} {noun_phrase}"


def clean(s):
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip(" ,.;")


def first_negator(text):
    """Earliest negator match (token regex above OR a contraction).
    Returns (start, end, word) or None."""
    cands = []
    m = NEGATOR_TOKEN_RE.search(text)
    if m:
        cands.append((m.start(), m.end(), m.group(0).lower()))
    m2 = CONTRACTION_NEG_RE.search(text)
    if m2:
        cands.append((m2.start(), m2.end(), m2.group(0).lower()))
    return min(cands) if cands else None


def _before_comma(span):
    """Use only the text before the first comma when it still contains a
    content word ("a double-decker bus , visible directly ..." -> the bus)."""
    first = span.split(",", 1)[0]
    return first if re.search(r"[a-z]{3,}", first.lower()) else span


def head_entity(span):
    """Head noun of a referring-expression span: last token before the
    first preposition/participle/relative-pronoun cut; two-word COCO
    categories ('teddy bear') kept whole."""
    span = _before_comma(span)
    toks = re.findall(r"[a-zA-Z'-]+", span.lower())
    kept = []
    for t in toks:
        if kept and (t in ENTITY_CUT or (t.endswith("ing") and len(t) > 4)):
            break
        kept.append(t)
    kept = [t for t in kept if t not in DETERMINERS]
    if not kept:
        return None
    if len(kept) >= 2 and f"{kept[-2]} {kept[-1]}" in COCO_MULTIWORD:
        return f"{kept[-2]} {kept[-1]}"
    if kept[-1].replace("-", " ") in COCO_MULTIWORD:
        return kept[-1].replace("-", " ")
    return kept[-1]


def head_entity_full(span):
    ent = head_entity(span)
    if ent in PARTITIVES:
        m = re.search(r"\bof\b(.*)$", span.lower())
        if m:
            inner = head_entity(m.group(1))
            if inner:
                return inner
    return ent


def np_tail(tail):
    """First noun phrase of a negated tail: stop at a preposition, relative
    pronoun, or -ing verb once at least one token is kept."""
    kept = []
    for t in tail.split():
        tl = t.lower()
        if kept and (tl in NP_STOP or (tl.endswith("ing") and len(tl) > 4)):
            break
        kept.append(t)
    return " ".join(kept)


def np_with_article(np):
    toks = np.split()
    if not toks:
        return np
    if toks[0].lower() in PRONOUN_TAIL:
        return " ".join([PRONOUN_TAIL[toks[0].lower()]] + toks[1:])
    if toks[0].lower() in DETERMINERS:
        return np
    head = toks[-1].lower()
    if head.endswith("s") and not head.endswith("ss"):   # plural / mass-plural: no article
        return np
    return f"{article(toks[0])} {np}"


def tail_after(post):
    """Text after the negator up to the first clause boundary, minus
    leading copula/aux/adverbs, capped at 8 words."""
    piece = CLAUSE_CUT_RE.split(post, maxsplit=1)[0]
    toks = piece.split()
    while toks and (toks[0].lower() in COPULA_AUX or toks[0].lower() in _ADVERB_SKIP_WORDS
                    or (toks[0].lower().endswith("ly") and len(toks[0]) > 3)):
        toks = toks[1:]
    return " ".join(toks[:8])


def parse_phrase(text):
    t = clean(re.sub(r"\s*-\s*", "-", text.lower()))
    if NUMBERING_RE.search(t):
        return {"type": "NUMBERING"}
    neg = first_negator(t)
    if neg is None:
        return {"type": "NUMBERING"}
    start, end, neg_word = neg
    pre, post = t[:start], t[end:]

    # negative-pronoun forms where "no" is only part of the negated word
    pron_key = next((k for k in PRONOUN_MAP if t[start:].startswith(k)), None)
    if pron_key is not None:
        tail_text = tail_after(t[start + len(pron_key):])
        tail_text = (PRONOUN_MAP[pron_key] + (" " + tail_text if tail_text else "")).strip()
        first_word = "one"
    else:
        tail_text = tail_after(post)
        first_word = _first_content_word_after_negator(t[start:]) or ""

    entity = head_entity_full(pre) if re.search(r"[a-z]{3,}", pre) else None
    if entity is None:
        entity = head_entity_full(post) if not tail_text else head_entity_full(tail_text)
    entity = entity or "object"

    core = clean(pre)
    toks = core.split()
    while toks and toks[-1].lower() in TRAILING_JUNK:
        toks = toks[:-1]
    core = " ".join(toks) if toks else ""
    core = with_article(core) if core else f"{article(entity)} {entity}"

    lex_type = WORD_TO_TYPE.get(first_word)
    attr_word = None
    is_not_form = neg_word in {"not", "never"} or neg_word.endswith("n't") or neg_word == "cannot"
    if pron_key is not None:
        etype = "EXIST_PART"
        violation = f"{article(entity)} {entity} with {tail_text}"
    elif is_not_form and first_word in HAVE_VERBS:
        etype = "EXIST_PART"
        rest = tail_text.split(None, 1)
        obj_np = np_tail(rest[1]) if len(rest) > 1 else ""
        violation = f"{article(entity)} {entity} with {np_with_article(obj_np)}"
    elif not is_not_form:
        # no / without / lacking / missing ...: the negated thing is an
        # object or part, even when it starts with an adjective ("no red pillow")
        etype = "EXIST_PART"
        violation = f"{article(entity)} {entity} with {np_with_article(np_tail(tail_text))}"
    elif lex_type in ADJ_TYPES:
        etype = "ATTRIBUTE"
        attr_word = first_word
        violation = f"{article(attr_word)} {attr_word} {entity}"
    elif lex_type == "position" or (first_word.endswith("ing") and len(first_word) > 4):
        etype = "ACTION"
        violation = f"{article(entity)} {entity} {tail_text}"
    elif first_word in PREPS or lex_type == "state":
        etype = "RELATION"
        violation = f"{article(entity)} {entity} {tail_text}"
    else:
        etype = "OTHER"
        violation = f"{article(entity)} {entity} {tail_text}"

    return {"type": etype, "entity": entity, "attr_word": attr_word,
            "violation": clean(violation), "anchor": f"{article(entity)} {entity}",
            "core": core, "negator": neg_word, "tail": tail_text}


# =============================================================================
# Evaluation
# =============================================================================
def latency_stats(latencies_s):
    arr = np.array(latencies_s) * 1000.0
    return {"n": len(arr), "mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
            "p90_ms": float(np.percentile(arr, 90)), "total_s": float(arr.sum() / 1000.0)}


def score_all(entries, args, clip_model, tok_clip, preprocess, device, use_correction_mode):
    """use_correction_mode=False -> baseline (plain CLIP, no correction).
    use_correction_mode=True -> fix (fully_automatic_c1: rule-based
    core/violation, no hand-verification, no decomposer -- see module
    docstring)."""
    import torch
    from PIL import Image
    from tqdm import tqdm

    def clip_sim(text, crop):
        tokens = tok_clip([text]).to(device)
        with torch.no_grad():
            tf = clip_model.encode_text(tokens)
            tf = tf / tf.norm(dim=-1, keepdim=True)
        cimg = preprocess(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            cf = clip_model.encode_image(cimg)
            cf = cf / cf.norm(dim=-1, keepdim=True)
        return float((tf @ cf.T).item())

    n_total = n_correct = n_missing_img = n_fallback = 0
    type_correct, type_total = {}, {}
    latencies = []
    desc = "fix: scoring" if use_correction_mode else "baseline: scoring"

    for idx, e in enumerate(tqdm(entries, desc=desc)):
        img_path = os.path.join(args.image_root, str(e[TRIPLET_KEYS["image"]]))
        if not os.path.isfile(img_path):
            n_missing_img += 1
            continue

        img = Image.open(img_path).convert("RGB")  # disk I/O excluded from the timer
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pos_box, neg_box = e[TRIPLET_KEYS["bbox_pos"]], get_bbox_neg(e)
        pos_crop, neg_crop = crop_patch(img, pos_box), crop_patch(img, neg_box)
        phrase = e[TRIPLET_KEYS["text"]]

        parsed = parse_phrase(phrase)
        ptype = parsed["type"]
        core, violation = parsed.get("core"), parsed.get("violation")
        use_correction = use_correction_mode and ptype != "NUMBERING" and core and violation

        final = {}
        for side, crop in (("pos", pos_crop), ("neg", neg_crop)):
            if use_correction:
                final[side] = clip_sim(core, crop) - clip_sim(violation, crop)
            else:
                final[side] = clip_sim(phrase, crop)
        if use_correction_mode and not use_correction:
            n_fallback += 1

        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)

        correct = final["pos"] > final["neg"]
        n_total += 1
        n_correct += int(correct)
        type_total[ptype] = type_total.get(ptype, 0) + 1
        type_correct[ptype] = type_correct.get(ptype, 0) + int(correct)

    lat = latency_stats(latencies)
    acc = 100 * n_correct / n_total if n_total else None
    type_acc = {t: 100 * type_correct[t] / type_total[t] for t in type_total}
    return {"n_total": n_total, "n_correct": n_correct, "accuracy": acc,
           "n_missing_img": n_missing_img, "n_fallback": n_fallback,
           "type_accuracy": type_acc, "type_n": type_total, "latency": lat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-file", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--out-dir", default="./outputs_negrefcocog_final")
    args = ap.parse_args()

    import torch
    import open_clip
    import pandas as pd
    from pathlib import Path

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    entries = json.load(open(args.ann_file))
    print(f"NegRefCOCOg: {len(entries)} triplets total (reading ONLY {args.ann_file})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained)
    clip_model = clip_model.eval().to(device)
    tok_clip = open_clip.get_tokenizer(args.clip_model)

    # Warm-up (not recorded): first-call CUDA/cuDNN initialisation would
    # otherwise land in the first timed query.
    score_all(entries[:5], args, clip_model, tok_clip, preprocess, device, use_correction_mode=True)
    score_all(entries[:5], args, clip_model, tok_clip, preprocess, device, use_correction_mode=False)

    print("\n[1/2] Baseline: plain CLIP (no correction)")
    base = score_all(entries, args, clip_model, tok_clip, preprocess, device, use_correction_mode=False)

    print("\n[2/2] Fix: fully_automatic_c1 (rule-based core/violation, no hand-"
          "verification, no decomposer -- see module docstring)")
    fix = score_all(entries, args, clip_model, tok_clip, preprocess, device, use_correction_mode=True)

    print(f"\n{'='*90}\nBASELINE vs FIX (n={base['n_total']} scored, "
          f"{base['n_missing_img']} missing images skipped)\n{'='*90}")
    print(f"  baseline (plain CLIP)   acc={base['accuracy']:.2f}%  "
          f"latency={base['latency']['mean_ms']:.1f}ms/query")
    print(f"  fix (fully_automatic_c1) acc={fix['accuracy']:.2f}%  "
          f"latency={fix['latency']['mean_ms']:.1f}ms/query  "
          f"({fix['n_fallback']}/{fix['n_total']} fell back to plain CLIP -- "
          f"no negation found, type==NUMBERING)")
    print("By auto-detected type:")
    for t in sorted(base["type_n"], key=lambda t: -base["type_n"][t]):
        print(f"  {t:12s} n={base['type_n'][t]:4d}   baseline={base['type_accuracy'][t]:6.2f}%   "
              f"fix={fix['type_accuracy'].get(t, float('nan')):6.2f}%")
    print(f"{'='*90}")

    pd.DataFrame([
        {"variant": "baseline", "accuracy": base["accuracy"], "n": base["n_total"],
         "latency_ms_mean": base["latency"]["mean_ms"],
         "latency_ms_median": base["latency"]["median_ms"]},
        {"variant": "fix", "accuracy": fix["accuracy"], "n": fix["n_total"],
         "latency_ms_mean": fix["latency"]["mean_ms"],
         "latency_ms_median": fix["latency"]["median_ms"],
         "n_fallback_no_negation": fix["n_fallback"]},
    ]).to_csv(out / "negrefcocog_final_results.csv", index=False)
    print(f"Wrote {out}/negrefcocog_final_results.csv")

    # Per-semantics breakdown by the parser's own annotation-free type:
    # EXIST_PART=existence, ATTRIBUTE=attribute/state, ACTION=event,
    # RELATION=relation, OTHER/NUMBERING=other.
    pd.DataFrame([
        {"type": ty, "n": base["type_n"][ty],
         "baseline_acc": base["type_accuracy"][ty],
         "fix_acc": fix["type_accuracy"].get(ty, float("nan"))}
        for ty in sorted(base["type_n"], key=lambda k: -base["type_n"][k])
    ]).to_csv(out / "negrefcocog_final_by_type.csv", index=False)
    print(f"Wrote {out}/negrefcocog_final_by_type.csv")


if __name__ == "__main__":
    main()
