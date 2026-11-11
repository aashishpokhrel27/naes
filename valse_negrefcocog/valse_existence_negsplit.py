"""
VALSE-Existence with NegSplit deciding which side is negated and what is denied.

The scoring is the same detector-threshold polarity reflection as valse_existence_final.py, but nothing about the
caption is decided by rules: no negator list (has_negator) and no first-content-word heuristic for the detector query.

    parse caption and foil with NegSplit
    exactly one side has route bare/hybrid (negated) and the other is positive -> a clean pair
    query    = the denied scope (neg_obj) of the negated side (--query-mode head trims it at the first preposition/participle)
    d        = detector confidence for the query in the image;  z = d - tau
    score    = +z for the affirmative side, -z for the negated side       (polarity reflection about the detector threshold tau)
    otherwise (both or neither negated, or no query) -> plain CLIP similarity for both sides

NegSplit is text-only and was trained on CC3M + our own semantics; nothing from VALSE was used to build it.

  python valse_existence_negsplit.py --valse-json ./existence.json \
      --image-root /path/to/coco_images --negsplit-model ../negsplit/checkpoints/scratch \
      --tau-owl 0.12 --owlv2-model google/owlv2-base-patch16-ensemble --query-mode full --out-dir ./outputs_negsplit_owlv2

Note (release package): paths adjusted relative to release_package/valse_negrefcocog/
(originally final_results/valse_existence/ two levels below the repo root).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "negsplit"))
import valse_existence_final as vf  # noqa: E402
from negsplit import load_negsplit, n_params, parse_captions  # noqa: E402

HEAD_STOP = {"in", "on", "at", "from", "by", "near", "inside", "outside", "behind", "under", "over", "beside", "with",
             "of", "visible", "shown", "pictured", "seen", "present", "included", "found", "here", "there"}


def head_of(scope):
    """--query-mode head: cut the denied scope at the first preposition / participle ('people in the photo' -> 'people')."""
    ws = (scope or "").split()
    out = []
    for w in ws:
        if w.lower() in HEAD_STOP and out:
            break
        out.append(w)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valse-json", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--negsplit-model", required=True)
    ap.add_argument("--query-mode", choices=["full", "head"], default="full")
    ap.add_argument("--min-mturk-agreement", type=int, default=2)
    ap.add_argument("--tau-owl", type=float, default=0.12)
    ap.add_argument("--owlv2-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--out-dir", default="./outputs_valse_negsplit")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model, _, preprocess = open_clip.create_model_and_transforms(vf.CLIP_MODEL, pretrained=vf.CLIP_PRETRAINED)
    clip_model = clip_model.eval().to(device)
    tok_clip = open_clip.get_tokenizer(vf.CLIP_MODEL)
    ns_model, ns_tok = load_negsplit(args.negsplit_model, device)
    print(f"NegSplit: {args.negsplit_model} ({n_params(ns_model)/1e6:.3f}M parameters) | query mode: {args.query_mode}")

    data = json.load(open(args.valse_json))
    entries = list(data.values()) if isinstance(data, dict) else data
    cache = []
    for e in tqdm(entries, desc="loading + filtering"):
        if e.get(vf.PHENOMENON_KEY, vf.PHENOMENON_VALUE) != vf.PHENOMENON_VALUE:
            continue
        mturk = e.get(vf.MTURK_KEY, {})
        if mturk and mturk.get(vf.CAPTION_KEY, 3) < args.min_mturk_agreement:
            continue
        p = vf.resolve_image_path(e, args.image_root)
        if p is not None:
            cache.append((e, p))
    print(f"usable pairs: {len(cache)}")

    det_model, det_proc = vf.load_open_vocab_detector(device, args.owlv2_model)

    def encode(pil):
        with torch.no_grad():
            f = clip_model.encode_image(preprocess(pil).unsqueeze(0).to(device))
            return f / f.norm(dim=-1, keepdim=True)

    def sims(e, f):
        return vf._clip_sim(e[vf.CAPTION_KEY], f, clip_model, tok_clip, device), \
               vf._clip_sim(e[vf.FOIL_KEY], f, clip_model, tok_clip, device)

    def fix(e, pil):
        f = encode(pil)
        pc, pf = parse_captions([e[vf.CAPTION_KEY], e[vf.FOIL_KEY]], ns_model, ns_tok, device)
        neg_c, neg_f = pc["route"] != "positive", pf["route"] != "positive"
        detail = {"route_caption": pc["route"], "route_foil": pf["route"], "neg_obj_caption": pc["neg_obj"],
                  "neg_obj_foil": pf["neg_obj"], "query": None, "d": None}
        if neg_c == neg_f:
            detail["case"] = "no_clean_pair"
            return (*sims(e, f), detail)
        neg_parse = pc if neg_c else pf
        query = neg_parse["neg_obj"]
        query = head_of(query) if args.query_mode == "head" else query
        if not query:
            detail["case"] = "no_query"
            return (*sims(e, f), detail)
        d = vf.open_vocab_confidence(pil, query, det_model, det_proc, device)
        z = d - args.tau_owl
        detail.update({"case": "reflected", "query": query, "d": d})
        return (-z if neg_c else z), (-z if neg_f else z), detail

    for e, p in cache[:5]:                                     # warm-up, not recorded
        fix(e, Image.open(p).convert("RGB"))
    n_base = n_fix = 0
    lat_base, lat_fix, rows = [], [], []
    for e, p in tqdm(cache, desc="scoring"):
        pil = Image.open(p).convert("RGB")
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cb, fb = sims(e, encode(pil))
        if device == "cuda":
            torch.cuda.synchronize()
        lat_base.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cf_, ff, detail = fix(e, pil)
        if device == "cuda":
            torch.cuda.synchronize()
        lat_fix.append(time.perf_counter() - t0)
        ok_b, ok_f = cb > fb, cf_ > ff
        n_base += int(ok_b)
        n_fix += int(ok_f)
        rows.append({"caption": e[vf.CAPTION_KEY], "foil": e[vf.FOIL_KEY], "correct_baseline": int(ok_b),
                     "correct_negsplit": int(ok_f), **detail})
    n = len(cache)
    det = pd.DataFrame(rows)
    det.to_csv(out / "valse_negsplit_details.csv", index=False)
    print(f"\n{'=' * 80}\nVALSE-Existence, n={n}, NegSplit={Path(args.negsplit_model).name}, detector={args.owlv2_model}, "
          f"tau={args.tau_owl:g}, query={args.query_mode}\n{'=' * 80}")
    print(f"  baseline (plain CLIP)   acc={100*n_base/n:.2f}%   {1000*np.mean(lat_base):.1f} ms/pair")
    print(f"  NegSplit + reflection   acc={100*n_fix/n:.2f}%   {1000*np.mean(lat_fix):.1f} ms/pair")
    print("  cases:", det["case"].value_counts().to_dict())
    clean = det[det["case"] == "reflected"]
    if len(clean):
        print(f"  accuracy on the {len(clean)} clean pairs: {100*clean.correct_negsplit.mean():.2f}% "
              f"(baseline on the same pairs {100*clean.correct_baseline.mean():.2f}%)")
    pd.DataFrame([{"variant": "baseline", "accuracy": 100 * n_base / n, "n": n, "latency_ms_mean": 1000 * np.mean(lat_base)},
                  {"variant": f"negsplit_{args.query_mode}", "accuracy": 100 * n_fix / n, "n": n,
                   "latency_ms_mean": 1000 * np.mean(lat_fix)}]).to_csv(out / "valse_negsplit_results.csv", index=False)
    print(f"wrote {out}/valse_negsplit_results.csv and valse_negsplit_details.csv")


if __name__ == "__main__":
    main()
