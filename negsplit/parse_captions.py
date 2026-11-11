"""
Run NegSplit on captions and print, for each: route, predicate, affirmed, negated, neg_obj, counterfactual.

  cd negsplit
  python parse_captions.py --model checkpoints/scratch --text "An image of a cat, but not a dog." "There are no people in the picture."
  python parse_captions.py --model checkpoints/scratch --mcq-csv ../retrieval/COCO-MCQ.csv --n 30 --out parses_mcq.csv
  python parse_captions.py --model checkpoints/scratch --valse-json ../coco_detector_correction/existence.json --n 30
  python parse_captions.py --model checkpoints/scratch --negref-json ../coco_detector_correction/NegRefCOCOg.json --n 40
"""
import argparse
import ast
import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from negsplit import load_negsplit, n_params, parse_captions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", nargs="*", default=None)
    ap.add_argument("--mcq-csv", default=None)
    ap.add_argument("--hybrid-csv", default=None, help="NegBench retrieval csv (captions column)")
    ap.add_argument("--valse-json", default=None, help="VALSE existence.json (caption and foil)")
    ap.add_argument("--negref-json", default=None, help="NegRefCOCOg.json (phrase)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_negsplit(args.model, device)
    print(f"NegSplit: {args.model} ({n_params(model)/1e6:.3f}M parameters)")

    caps = list(args.text or [])
    if args.mcq_csv:
        df = pd.read_csv(args.mcq_csv)
        caps += [str(c) for col in ["caption_0", "caption_1", "caption_2", "caption_3"] for c in df[col]]
    if args.hybrid_csv:
        for v in pd.read_csv(args.hybrid_csv)["captions"]:
            caps += [str(c) for c in ast.literal_eval(v)]
    if args.valse_json:
        for v in json.load(open(args.valse_json)).values():
            caps += [v["caption"], v["foil"]]
    if args.negref_json:
        caps += [x["phrase"] for x in json.load(open(args.negref_json))]
    res = parse_captions(caps, model, tok, device)
    if args.out:
        pd.DataFrame(res).to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(res)} captions)")
    print("routes:", pd.Series([r["route"] for r in res]).value_counts().to_dict())
    random.seed(0)
    sample = res if len(res) <= args.n else random.sample(res, args.n)
    for r in sample:
        print(f"\n  caption:        {r['caption']}\n  route:          {r['route']}   predicate: {r['predicate']}\n"
              f"  affirmed:       {r['affirmed']}\n  negated:        {r['negated']}\n"
              f"  neg_obj:        {r['neg_obj']}\n  counterfactual: {r['counterfactual']}")


if __name__ == "__main__":
    main()
