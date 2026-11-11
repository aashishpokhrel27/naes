"""
NegRefCOCOg with NegSplit doing the parsing.

Same scoring as negrefcocog_final.py:   score(region) = sim_CLIP(core, region) - sim_CLIP(counterfactual, region)
but core and counterfactual come from NegSplit (text-only, trained on CC3M + our own semantics, nothing from
NegRefCOCOg), not from the hand-written regex parser:

    core            = NegSplit's affirmed part            "a squat green vase"
    counterfactual  = affirmed + the negated span with its negation flipped     "a squat green vase with flowers in it"
    route positive (no negation found), route bare (nothing affirmed) or no counterfactual -> plain CLIP on the phrase

One run reports three rows: plain CLIP, the regex-parser fix (previous result), and NegSplit.

  python negrefcocog_negsplit.py --ann-file ./NegRefCOCOg.json \
      --image-root /path/to/coco_images/train2014 \
      --negsplit-model ../negsplit/checkpoints/scratch --out-dir ./outputs_negsplit_scratch

Note (release package): paths adjusted relative to release_package/valse_negrefcocog/
(originally final_results/negrefcocog/ two levels below the repo root).
"""
import argparse
import json
import os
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
import negrefcocog_final as nf  # noqa: E402
from negsplit import load_negsplit, n_params, parse_captions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-file", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--negsplit-model", required=True)
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--out-dir", default="./outputs_negrefcocog_negsplit")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model, _, preprocess = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.clip_pretrained)
    clip_model = clip_model.eval().to(device)
    tok_clip = open_clip.get_tokenizer(args.clip_model)
    ns_model, ns_tok = load_negsplit(args.negsplit_model, device)
    print(f"NegSplit: {args.negsplit_model} ({n_params(ns_model)/1e6:.3f}M parameters)")
    entries = json.load(open(args.ann_file))

    def clip_sim(text, crop):
        with torch.no_grad():
            tf = clip_model.encode_text(tok_clip([text]).to(device))
            tf = tf / tf.norm(dim=-1, keepdim=True)
            cf = clip_model.encode_image(preprocess(crop).unsqueeze(0).to(device))
            cf = cf / cf.norm(dim=-1, keepdim=True)
        return float((tf @ cf.T).item())

    def run(mode, subset=None):
        rows, lat = [], []
        for e in tqdm(subset or entries, desc=mode):
            path = os.path.join(args.image_root, str(e[nf.TRIPLET_KEYS["image"]]))
            if not os.path.isfile(path):
                continue
            img = Image.open(path).convert("RGB")
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pos_crop = nf.crop_patch(img, e[nf.TRIPLET_KEYS["bbox_pos"]])
            neg_crop = nf.crop_patch(img, nf.get_bbox_neg(e))
            phrase = e[nf.TRIPLET_KEYS["text"]]
            core = viol = None
            info = {"route": "", "rule_type": ""}
            if mode == "rules":
                p = nf.parse_phrase(phrase)
                info["rule_type"] = p["type"]
                if p["type"] != "NUMBERING":
                    core, viol = p.get("core"), p.get("violation")
            elif mode == "negsplit":
                p = parse_captions([phrase], ns_model, ns_tok, device)[0]
                info["route"] = p["route"]
                if p["route"] == "hybrid" and p["affirmed_raw"] and p["counterfactual"]:
                    core, viol = p["affirmed_raw"], p["counterfactual"].rstrip(".")
            used = bool(core and viol)
            s = {}
            for side, crop in (("pos", pos_crop), ("neg", neg_crop)):
                s[side] = clip_sim(core, crop) - clip_sim(viol, crop) if used else clip_sim(phrase, crop)
            if device == "cuda":
                torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
            rows.append({"phrase": phrase, "correct": int(s["pos"] > s["neg"]), "corrected": int(used), **info,
                         "core": core or "", "counterfactual": viol or ""})
        return pd.DataFrame(rows), 1000 * float(np.mean(lat))

    run("negsplit", entries[:5])                              # warm-up
    base, lb = run("baseline")
    rules, lr = run("rules")
    ns, ln = run("negsplit")
    n = len(base)
    print(f"\n{'=' * 90}\nNegRefCOCOg, n={n}, NegSplit={Path(args.negsplit_model).name}\n{'=' * 90}")
    for name, d, l in (("plain CLIP", base, lb), ("regex parser (previous fix)", rules, lr), ("NegSplit", ns, ln)):
        print(f"  {name:28s} acc={100*d.correct.mean():.2f}% ({int(d.correct.sum())}/{len(d)})   {l:.1f} ms/expression   "
              f"corrected {int(d.corrected.sum())}/{len(d)}")
    print("NegSplit by route:")
    for r, g in ns.groupby("route"):
        b = base.loc[g.index, "correct"].mean()
        print(f"  {r:9s} n={len(g):4d}   plain CLIP={100*b:6.2f}%   NegSplit={100*g.correct.mean():6.2f}%   corrected={int(g.corrected.sum())}")
    ns["baseline_correct"] = base["correct"].values
    ns["rules_correct"] = rules["correct"].values
    ns["rule_type"] = rules["rule_type"].values
    print("NegSplit vs the regex parser's own type (annotation-free):")
    for t, g in ns.groupby("rule_type"):
        print(f"  {t:10s} n={len(g):4d}   plain CLIP={100*g.baseline_correct.mean():6.2f}%   regex fix={100*g.rules_correct.mean():6.2f}%   "
              f"NegSplit={100*g.correct.mean():6.2f}%")
    ns.to_csv(out / "negrefcocog_negsplit_details.csv", index=False)
    pd.DataFrame([{"variant": "baseline", "accuracy": 100 * base.correct.mean(), "n": n, "latency_ms": lb},
                  {"variant": "regex_parser", "accuracy": 100 * rules.correct.mean(), "n": n, "latency_ms": lr},
                  {"variant": "negsplit", "accuracy": 100 * ns.correct.mean(), "n": n, "latency_ms": ln}]
                 ).to_csv(out / "negrefcocog_negsplit_results.csv", index=False)
    print(f"wrote {out}/negrefcocog_negsplit_results.csv and negrefcocog_negsplit_details.csv")


if __name__ == "__main__":
    main()
