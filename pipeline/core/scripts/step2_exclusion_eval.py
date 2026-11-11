"""Compare Step-2 flooring with affirmative-score winner exclusion.

Uses existing fold-0 pooled image caches; never changes published outputs.
For unmatched pure negatives, exclusion variants substitute affirmative
object similarity, rank all candidates, then select the best eligible one.
Reports ordinary argmax (mean similarity across views) and the existing
two-view rank fusion separately. Scores themselves are not penalized.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
ISSUE = ROOT / "cache"
sys.path.insert(0, str(ROOT / "coco_detector_correction"))
sys.path.insert(0, str(ROOT / "final_results"))
from mcq_held_out_minimal import (
    A_TEMPLATES_EXT, OBJ_TEMPLATES,
    _wrap, encode_texts, find_object_in_text, load_mcq_rows,
)
from spacy_span_adapter import classify_rows_with_negsplit, load_parser_span_decomposer


def select(views, excluded, method):
    """Return initial winner and best remaining candidate without changing scores.

    Rank fusion preserves the legacy ordinal-rank implementation, including
    its candidate-index tie policy. Exclusion occurs AFTER ranking. Multiple
    excluded candidates are skipped; no eligible candidate is an error.
    """
    eligible = ~excluded.reshape(-1, 4)
    if not eligible.any(dim=1).all():
        raise ValueError("A question has no eligible candidates")
    if method == "argmax":
        objective = views.mean(dim=0).reshape(-1, 4)
    else:
        ranks = []
        for v in views:
            order = v.reshape(-1, 4).argsort(dim=1, descending=True)
            rank = torch.empty_like(order, dtype=torch.float32)
            rank.scatter_(1, order, torch.arange(1, 5, dtype=torch.float32)
                          .expand_as(rank))
            ranks.append(rank)
        objective = -torch.stack(ranks).mean(dim=0)
    initial = objective.argmax(dim=1)
    pred = objective.masked_fill(~eligible, -torch.inf).argmax(dim=1)
    return initial, pred


def prepare(dataset, model, tok, parser, device, out):
    csv = ROOT / ("retrieval/COCO-MCQ.csv" if dataset == "coco" else
                  "coco_detector_correction/VOC2007-MCQ.csv")
    df, rows = load_mcq_rows(csv)
    rows = classify_rows_with_negsplit(rows, parser)
    cache_name = "pooled_c26576e2698b.pt" if dataset == "coco" else "pooled_4937dd29a65e.pt"
    pooled = torch.load(ISSUE / f"scripts/cache_{dataset}_original" / cache_name,
                        map_location="cpu", weights_only=True)
    paths = sorted(df["image_path"].unique())
    if len(paths) != len(pooled):
        raise ValueError("Image cache does not match dataset length")
    index = {p: i for i, p in enumerate(paths)}
    images = pooled[torch.tensor([index[r["image_path"]] for r in rows])]
    texts = []
    for template in A_TEMPLATES_EXT[:2]:
        texts.append([_wrap(r["a_text"], template) if r["caption_type"] == "hybrid"
                      else r["caption"] for r in rows])
    pn = [i for i, r in enumerate(rows) if r["caption_type"] == "pure_negative"]
    obj_texts = [OBJ_TEMPLATES[0].format(find_object_in_text(rows[i]["caption"]))
                 if find_object_in_text(rows[i]["caption"]) else rows[i]["caption"]
                 for i in pn]
    unique = sorted(set(texts[0] + texts[1] + obj_texts))
    print(f"{dataset}: encoding {len(unique)} distinct texts", flush=True)
    embeddings = encode_texts(unique, model, tok, device, batch_size=128).cpu()
    lookup = {t: i for i, t in enumerate(unique)}
    views = torch.stack([(embeddings[[lookup[t] for t in view]] * images).sum(-1)
                         for view in texts])
    affirmative = (embeddings[[lookup[t] for t in obj_texts]] * images[pn]).sum(-1)
    # Save inputs to make follow-up decision-rule experiments model-free.
    torch.save({"rows": rows, "views": views, "pn": pn, "affirmative": affirmative},
               out / f"{dataset}_score_inputs.pt")
    return rows, views, pn, affirmative


def evaluate(dataset, rows, views, pn, affirmative, out):
    split_path = ROOT / f"coco_detector_correction/{dataset}_mcq_kfold_5/fold0.json"
    split = json.loads(split_path.read_text())
    val_rows = set(split["val_row_idx"])
    val = np.array([q in val_rows for q in range(len(rows) // 4)])
    pn_val = torch.tensor(val[np.array(pn) // 4])
    lo, hi = torch.quantile(affirmative[pn_val], torch.tensor([0.02, 0.98])).tolist()
    reflected = (lo + hi - affirmative).clamp(lo, hi)
    # Legacy find_object_in_text resolves equal-length object-name ties via
    # a set-derived vocabulary order, which varies with Python's hash seed.
    # Anchor the legacy arm to its actual saved decisions and scores.
    reference_path = ISSUE / f"outputs/{dataset}_original/pureneg_scores.csv"
    reference = pd.read_csv(reference_path).set_index(["row_idx", "cap_idx"])
    reference = reference.loc[[(i // 4, i % 4) for i in pn]]
    if reference["no_floor_score"].isna().any():
        raise ValueError("Missing legacy candidate scores")
    reflected = torch.tensor(reference["no_floor_score"].to_numpy(), dtype=torch.float32)
    base = views.clone()
    base[:, pn] = reflected
    old = torch.zeros(len(rows), dtype=torch.bool)
    old[pn] = torch.tensor(reference["is_diff_floor"].to_numpy(), dtype=torch.bool)
    metadata = {"dataset": dataset, "split": str(split_path), "s_min": lo, "s_max": hi,
                "legacy_unmatched_test": int((old.reshape(-1, 4).any(dim=1).numpy() & ~val).sum()),
                "unresolved_neg_objects": sum(find_object_in_text(rows[i]["caption"]) is None for i in pn),
                "legacy_reference": str(reference_path),
                "exclusion": "substitute affirmative object similarity, rank full pool, skip excluded winners",
                "argmax": "argmax of mean similarity over the same two template views",
                "rank_fusion": "legacy ordinal ranks, average two views, skip excluded winners after fusion"}
    (out / f"{dataset}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # If object resolution fails there is no affirmative object score to
    # substitute; keep the legacy unknown-object exclusion policy and report it.
    variants = {"no_floor": (base, torch.zeros(len(rows), dtype=torch.bool))}
    floor = base.clone()
    floor[:, pn] = torch.tensor(reference["original_score"].to_numpy(), dtype=torch.float32)
    variants["floor_positive_only"] = (floor, torch.zeros_like(old))
    probe = base.clone()
    full_affirmative = torch.zeros(len(rows))
    full_affirmative[pn] = affirmative
    probe[:, old] = full_affirmative[old]
    variants["exclude_positive_only"] = (probe, old)
    gt = np.array([rows[q * 4]["correct_answer"] for q in range(len(val))])
    details = pd.DataFrame({"row_idx": np.arange(len(val)), "is_test": ~val,
                            "correct_answer": gt,
                            "template": [rows[q*4]["correct_answer_template"] for q in range(len(val))]})
    summary = []
    for method in ("argmax", "rank_fusion"):
        _, reference = select(*variants["floor_positive_only"], method)
        ref = reference.numpy()
        for name, (scores, excluded) in variants.items():
            initial, pred = select(scores, excluded, method)
            pred = pred.numpy()
            ok = pred == gt
            summary.append({"dataset": dataset, "method": method, "config": name,
                            "test_n": int((~val).sum()), "test_acc": float(ok[~val].mean()*100),
                            "changed_vs_original": int(((pred != ref) & ~val).sum()),
                            "gained_vs_original": int((ok & (ref != gt) & ~val).sum()),
                            "lost_vs_original": int((~ok & (ref == gt) & ~val).sum()),
                            "winner_skipped": int(((initial.numpy() != pred) & ~val).sum())})
            details[f"{method}_{name}_prediction"] = pred
            details[f"{method}_{name}_initial"] = initial.numpy()
    details.to_csv(out / f"{dataset}_predictions.csv", index=False)
    candidate_rows = []
    for pn_idx, i in enumerate(pn):
        r = rows[i]
        candidate_rows.append({"row_idx": i // 4, "cap_idx": i % 4,
                               "caption": r["caption"], "neg_object": find_object_in_text(r["caption"]),
                               "affirmative_similarity": float(affirmative[pn_idx]),
                               "reflected_similarity": float(reflected[pn_idx]),
                               "legacy_unmatched": bool(old[i]),
                               "positive_only_captions": json.dumps([x["caption"] for x in rows[i//4*4:i//4*4+4]
                                       if x["caption_type"] == "positive_only"])})
    pd.DataFrame(candidate_rows).to_csv(out / f"{dataset}_object_matches.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ISSUE / "outputs/step2_exclusion")
    ap.add_argument("--datasets", nargs="+", choices=("coco", "voc"), default=["coco", "voc"])
    ap.add_argument("--replay", action="store_true", help="Reuse saved score inputs, without loading models")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = tok = parser = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.replay:
        import open_clip
        print(f"Loading models on {device}", flush=True)
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
        model.eval()
        tok = open_clip.get_tokenizer("ViT-B-32")
        parser, _ = load_parser_span_decomposer(str(ROOT / "negsplit/checkpoints/scratch-v2"),
                                               str(ROOT / "decomposer"), device)
    summary = []
    for dataset in args.datasets:
        if args.replay:
            data = torch.load(args.out_dir / f"{dataset}_score_inputs.pt", weights_only=True)
            inputs = (data["rows"], data["views"], data["pn"], data["affirmative"])
        else:
            inputs = prepare(dataset, model, tok, parser, device, args.out_dir)
        summary.extend(evaluate(dataset, *inputs, args.out_dir))
    pd.DataFrame(summary).to_csv(args.out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
