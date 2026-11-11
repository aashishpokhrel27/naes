"""
Score NegSplit (and optionally the old DeBERTa + rules cascade) against the hand-annotated sentences.

  cd negsplit/annotation
  python score_annotations.py --gold annotate_me.csv --model ../checkpoints/scratch \
      --cascade-model ../../data_pipeline_v2/checkpoints/deberta-decomposer-v2

Metrics, all on real benchmark text: route (3-way), predicate (route != bare), negation found (route != positive),
negated-span exact match / token F1, affirmed-part exact match / F1, denied-scope (neg_obj) exact match / F1, per source.
Also writes annotation_errors.csv (every NegSplit mistake) and counterfactual_review.csv (predicted counterfactuals to
mark as acceptable or not by hand).
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "decomposer"))
from negsplit import affirmed_raw, load_negsplit, parse_captions  # noqa: E402

ROUTES = ("positive", "hybrid", "bare")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", (s or "").lower())).strip()


def f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    if not a and not b:
        return 1.0
    common = sum((Counter(a) & Counter(b)).values())
    if common == 0:
        return 0.0
    p, r = common / len(b), common / len(a)
    return 2 * p * r / (p + r)


def locate(text, sub):
    sub = (sub or "").strip(" ,;")
    if not sub:
        return None
    i = text.find(sub)
    if i < 0:
        i = text.lower().find(sub.lower())
    return None if i < 0 else (i, i + len(sub))


def cascade_predictions(texts, deb_dir, decomposer_dir, device=None):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    sys.path.insert(0, str(ROOT / "coco_detector_correction"))
    from mcq_held_out_minimal import classify_and_decompose, load_module
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(deb_dir)
    try:
        model = AutoModelForQuestionAnswering.from_pretrained(deb_dir)
    except ValueError:
        from transformers import BertForQuestionAnswering
        model = BertForQuestionAnswering.from_pretrained(deb_dir)
    model = model.eval().to(dev)
    common = load_module("decomposer_common", str(Path(decomposer_dir) / "common.py"))
    post = load_module("postprocess_c", str(Path(decomposer_dir) / "postprocess.py"))
    rows = [{"caption": t} for t in texts]
    classify_and_decompose(rows, model, tok, dev, common, post, 96, 128, 3)
    rmap = {"positive_only": "positive", "hybrid": "hybrid", "pure_negative": "bare"}
    return [{"route": rmap[r["caption_type"]], "negated": (r["b_text"] if r["caption_type"] == "hybrid" else
                                                            (r["caption"] if r["caption_type"] == "pure_negative" else "")) or "",
             "affirmed_raw": r["a_text"] if r["caption_type"] == "hybrid" else (r["caption"] if r["caption_type"] == "positive_only" else ""),
             "neg_obj": ""} for r in rows]


def evaluate(name, gold, pred):
    n = len(gold)
    g_route = gold["route"].tolist()
    p_route = [p["route"] for p in pred]
    out = {"system": name, "n": n, "route_acc": sum(a == b for a, b in zip(g_route, p_route)) / n,
           "predicate_acc": sum((a != "bare") == (b != "bare") for a, b in zip(g_route, p_route)) / n,
           "negation_found_acc": sum((a != "positive") == (b != "positive") for a, b in zip(g_route, p_route)) / n}
    neg_idx = [i for i, r in enumerate(g_route) if r != "positive"]
    hyb_idx = [i for i, r in enumerate(g_route) if r == "hybrid"]
    obj_idx = [i for i in neg_idx if str(gold.at[i, "neg_obj"]).strip() not in ("", "nan")]
    def col(i, k):
        v = pred[i].get(k)
        return v or ""
    out["negated_em"] = sum(norm(gold.at[i, "negated"]) == norm(col(i, "negated")) for i in neg_idx) / max(1, len(neg_idx))
    out["negated_f1"] = sum(f1(gold.at[i, "negated"], col(i, "negated")) for i in neg_idx) / max(1, len(neg_idx))
    out["affirmed_em(hybrid)"] = sum(norm(gold.at[i, "affirmed"]) == norm(col(i, "affirmed_raw")) for i in hyb_idx) / max(1, len(hyb_idx))
    out["affirmed_f1(hybrid)"] = sum(f1(gold.at[i, "affirmed"], col(i, "affirmed_raw")) for i in hyb_idx) / max(1, len(hyb_idx))
    if name.startswith("NegSplit"):
        out["neg_obj_em"] = sum(norm(gold.at[i, "neg_obj"]) == norm(col(i, "neg_obj")) for i in obj_idx) / max(1, len(obj_idx))
        out["neg_obj_f1"] = sum(f1(gold.at[i, "neg_obj"], col(i, "neg_obj")) for i in obj_idx) / max(1, len(obj_idx))
        # NegSplit's scope runs to the end of the clause ("apple is visible"), while an annotator may mark only the noun
        # phrase ("apple"): count a hit when every gold word (determiners ignored) is inside the predicted scope.
        dets = {"a", "an", "the", "any", "some"}
        def words(s):
            return [w for w in norm(s).split() if w not in dets]
        out["neg_obj_contains_gold"] = sum(set(words(gold.at[i, "neg_obj"])) <= set(words(col(i, "neg_obj"))) and bool(words(col(i, "neg_obj")))
                                           for i in obj_idx) / max(1, len(obj_idx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--model", required=True, help="NegSplit checkpoint dir")
    ap.add_argument("--cascade-model", default=None, help="DeBERTa decomposer dir: also score the old cascade")
    ap.add_argument("--decomposer-dir", default=str(ROOT / "decomposer"))
    ap.add_argument("--out-prefix", default="annotation")
    args = ap.parse_args()

    g = pd.read_csv(args.gold, dtype=str).fillna("")
    g = g[g["route"].str.strip() != ""].reset_index(drop=True)
    print(f"annotated rows: {len(g)}")
    bad = g[~g["route"].isin(ROUTES)]
    if len(bad):
        raise SystemExit(f"invalid route values in rows {bad['id'].tolist()}: use positive / hybrid / bare")
    aff, problems = [], []
    for i, r in g.iterrows():
        if r["route"] == "positive":
            aff.append(r["text"])
            continue
        span = locate(r["text"], r["negated"]) if r["route"] == "hybrid" else (0, len(r["text"]))
        if span is None:
            problems.append((r["id"], "negated is not a substring of text"))
            aff.append("")
            continue
        aff.append("" if r["route"] == "bare" else affirmed_raw(r["text"], *span))
        if str(r["neg_obj"]).strip() and str(r["neg_obj"]).strip(" ,.;").lower() not in (r["negated"] if r["route"] == "hybrid" else r["text"]).lower():
            problems.append((r["id"], "neg_obj is not inside the negated span"))
    if problems:
        print("PROBLEMS (fix these in the gold file):")
        for p in problems[:30]:
            print("  row", p[0], "-", p[1])
    g["affirmed"] = aff
    g.loc[g["route"] == "bare", "negated"] = g.loc[g["route"] == "bare", "text"]      # bare: the whole sentence is negated

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_negsplit(args.model, dev)
    pred = parse_captions(g["text"].tolist(), model, tok, dev)
    systems = [("NegSplit (" + Path(args.model).name + ")", pred)]
    if args.cascade_model:
        systems.append(("DeBERTa + cascade (word-count rule, regex rules)", cascade_predictions(g["text"].tolist(), args.cascade_model, args.decomposer_dir)))

    res = [evaluate(n, g, p) for n, p in systems]
    df = pd.DataFrame(res).set_index("system")
    pd.set_option("display.width", 250)
    print("\n" + df.round(4).T.to_string())
    print("\nNegSplit route confusion (rows = gold, cols = predicted):")
    print(pd.crosstab(g["route"], pd.Series([p["route"] for p in pred], name="predicted")))
    print("\nNegSplit per source:")
    per = []
    for s, sub in g.groupby("source"):
        idx = sub.index.tolist()
        per.append({"source": s, "n": len(idx),
                    "route_acc": sum(g.at[i, "route"] == pred[i]["route"] for i in idx) / len(idx),
                    "negated_f1": sum(f1(g.at[i, "negated"], pred[i]["negated"] or "") for i in idx if g.at[i, "route"] != "positive")
                    / max(1, sum(g.at[i, "route"] != "positive" for i in idx))})
    print(pd.DataFrame(per).round(4).to_string(index=False))
    df.to_csv(f"{args.out_prefix}_scores.csv")
    err = [{"id": g.at[i, "id"], "source": g.at[i, "source"], "text": g.at[i, "text"], "gold_route": g.at[i, "route"],
            "pred_route": pred[i]["route"], "gold_negated": g.at[i, "negated"], "pred_negated": pred[i]["negated"],
            "gold_neg_obj": g.at[i, "neg_obj"], "pred_neg_obj": pred[i]["neg_obj"]}
           for i in range(len(g)) if g.at[i, "route"] != pred[i]["route"]
           or norm(g.at[i, "negated"]) != norm(pred[i]["negated"] or "") or norm(g.at[i, "neg_obj"]) != norm(pred[i]["neg_obj"] or "")]
    pd.DataFrame(err).to_csv(f"{args.out_prefix}_errors.csv", index=False)
    cf = [{"id": g.at[i, "id"], "text": g.at[i, "text"], "counterfactual": pred[i]["counterfactual"], "acceptable(y/n)": ""}
          for i in range(len(g)) if pred[i]["counterfactual"]]
    pd.DataFrame(cf).to_csv("counterfactual_review.csv", index=False)
    print(f"\nwrote {args.out_prefix}_scores.csv, {args.out_prefix}_errors.csv ({len(err)} rows with any mismatch), "
          f"counterfactual_review.csv ({len(cf)} counterfactuals to mark y/n)")


if __name__ == "__main__":
    main()
