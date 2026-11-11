"""
Train NegSplit (negsplit.py) on the data written by make_data.py.

Per token: negated-span BIO (neg_head: cue + scope) and denied-scope BIO (obj_head: what follows the cue). Per caption: route
(positive / hybrid / bare) from a mean-pooled summary (route_head). The route is the predicate decision:
hybrid = a predicate survives in the affirmed part, bare = nothing affirmed is left, positive = no negation.

  cd negsplit
  python make_data.py --out-dir data
  python train_negsplit.py --arch scratch --data-dir data --out-dir checkpoints/scratch \
      --extra-text-csv ../data_pipeline_v2/data/pool/cc_pool.csv
  python train_negsplit.py --arch bert-tiny-pruned --epochs 10 --data-dir data --out-dir checkpoints/berttiny-pruned \
      --extra-text-csv ../data_pipeline_v2/data/pool/cc_pool.csv
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from negsplit import (ROUTES, TYPES, NegSplit, PrunedWordPiece, SmallTransformer, WordTokenizer,  # noqa: E402
                      build_pruned_bert, n_params, parse_captions, save_negsplit)

def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()


def token_labels(offsets, s, e):
    """BIO over tokens overlapping the char span [s, e); special tokens (offset 0,0) get -100."""
    labels, started = [], False
    for a, b in offsets:
        if a == b:
            labels.append(-100)
        elif a < e and b > s:
            labels.append(2 if started else 1)
            started = True
        else:
            labels.append(0)
    return labels


def build_examples(df, tok, max_length=64):
    ex = []
    texts = df["text"].astype(str).tolist()
    for i in range(0, len(texts), 2048):
        enc = tok(texts[i:i + 2048], max_length=max_length)
        for j in range(enc["input_ids"].shape[0]):
            r = df.iloc[i + j]
            L = int(enc["attention_mask"][j].sum())
            offs = [tuple(x) for x in enc["offset_mapping"][j][:L].tolist()]
            route = ROUTES.index(r["route"])
            ntype = TYPES.index(r["neg_type"]) if r.get("neg_type", "none") in TYPES else TYPES.index("none")
            zero = [0 if a != b else -100 for a, b in offs]
            if r["route"] == "positive":
                neg, obj = zero, list(zero)
            else:
                neg = token_labels(offs, int(r["neg_s"]), int(r["neg_e"]))
                obj = token_labels(offs, int(r["obj_s"]), int(r["obj_e"])) if int(r["obj_s"]) >= 0 else [-100] * L
                obj = [o if n != -100 else -100 for o, n in zip(obj, neg)]
            ex.append({"ids": enc["input_ids"][j][:L], "neg": torch.tensor(neg), "obj": torch.tensor(obj),
                      "route": route, "type": ntype})
    return ex


def collate(batch, pad_id):
    L = max(len(b["ids"]) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    mask = torch.zeros(B, L, dtype=torch.long)
    neg = torch.full((B, L), -100, dtype=torch.long)
    obj = torch.full((B, L), -100, dtype=torch.long)
    route = torch.zeros(B, dtype=torch.long)
    typ = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n], mask[i, :n], neg[i, :n], obj[i, :n], route[i], typ[i] = \
            b["ids"], 1, b["neg"], b["obj"], b["route"], b["type"]
    return ids, mask, neg, obj, route, typ


@torch.no_grad()
def evaluate(model, tok, df, device):
    model.eval()
    res = parse_captions(df["text"].astype(str).tolist(), model, tok, device)
    d = df.reset_index(drop=True)
    pred_route = np.array([r["route"] for r in res])
    gold_route = d["route"].to_numpy()
    out = {"route_acc": float((pred_route == gold_route).mean())}
    for k in ROUTES:
        m = gold_route == k
        if m.any():
            out[f"route_acc_{k}"] = float((pred_route[m] == k).mean())
    pred_type = np.array([r["neg_type"] for r in res])
    gold_type = d["neg_type"].to_numpy() if "neg_type" in d.columns else np.full(len(d), "none")
    neg_rows = gold_route != "positive"
    if neg_rows.any():
        out["type_acc"] = float((pred_type[neg_rows] == gold_type[neg_rows]).mean())
        for k in TYPES:
            if k == "none":
                continue
            m = (gold_type == k) & neg_rows
            if m.any():
                out[f"type_acc_{k}"] = float((pred_type[m] == k).mean())
    hyb = np.where(gold_route == "hybrid")[0]
    if len(hyb):
        out["hybrid_negated_em"] = float(np.mean([res[i]["negated"] is not None and res[i]["negated"].strip() == str(d.at[i, "negated"]).strip() for i in hyb]))
        out["hybrid_affirmed_em"] = float(np.mean([res[i]["affirmed"] == d.at[i, "affirmed"] for i in hyb]))
    has_obj = np.where((d["obj_s"].to_numpy() >= 0) & (gold_route != "positive"))[0]
    if len(has_obj):
        out["obj_em"] = float(np.mean([norm(res[i]["neg_obj"]) == norm(d.at[i, "neg_obj"]) for i in has_obj]))
    cf = [i for i in hyb if isinstance(d.at[i, "counterfactual"], str) and d.at[i, "counterfactual"]]
    if cf:
        out["counterfactual_em"] = float(np.mean([res[i]["counterfactual"].lower() == d.at[i, "counterfactual"].lower() for i in cf]))
    return out, res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=["scratch", "bert-tiny-pruned"], required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-size", type=int, default=None, help="subsample training rows (data-size curve)")
    ap.add_argument("--extra-text-csv", default=None, help="CC3M pool csv (caption column), used only to build the vocabulary")
    ap.add_argument("--vocab-size", type=int, default=12000)
    ap.add_argument("--bert-name", default="prajjwal1/bert-tiny")
    ap.add_argument("--tokenizer-name", default="bert-base-uncased")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (scratch) / 1e-4 (bert-tiny-pruned)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = args.lr or (1e-3 if args.arch == "scratch" else 1e-4)
    dd = Path(args.data_dir)
    tr, dv, ho = pd.read_csv(dd / "train.csv"), pd.read_csv(dd / "dev.csv"), pd.read_csv(dd / "dev_heldout.csv")
    for d in (tr, dv, ho):
        d["affirmed"] = d["affirmed"].fillna("")
        d["negated"] = d["negated"].fillna("")
        d["neg_obj"] = d["neg_obj"].fillna("")
        d["counterfactual"] = d["counterfactual"].fillna("")
        if "neg_type" not in d.columns:               # data built before the type head existed
            d["neg_type"] = "none"
        d["neg_type"] = d["neg_type"].fillna("none")
    if args.train_size and args.train_size < len(tr):
        tr = tr.sample(n=args.train_size, random_state=args.seed).reset_index(drop=True)
    print(f"Train: {len(tr)} | Dev: {len(dv)} | Held-out patterns: {len(ho)} | arch={args.arch} | lr={lr}")
    print("train routes:", tr.route.value_counts().to_dict())

    vocab_texts = tr["text"].astype(str).tolist()
    if args.extra_text_csv:
        extra = pd.read_csv(args.extra_text_csv, usecols=["caption"])["caption"].dropna().astype(str).tolist()
        print(f"  vocabulary text: +{len(extra)} unlabeled CC3M captions")
        vocab_texts += extra
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.arch == "scratch":
        tok = WordTokenizer.build(vocab_texts, max_size=args.vocab_size)
        enc = SmallTransformer(tok.size, args.d, args.layers, args.heads, args.ff)
        cfg = {"arch": "scratch", "d": args.d, "layers": args.layers, "heads": args.heads, "ff": args.ff}
    else:
        tok = PrunedWordPiece.build(args.tokenizer_name, vocab_texts, max_size=args.vocab_size,
                                    work_dir=str(out / "base_tokenizer_build"))
        enc = build_pruned_bert(args.bert_name, tok.keep_ids)
        keys = ["vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                "hidden_act", "hidden_dropout_prob", "attention_probs_dropout_prob", "max_position_embeddings",
                "type_vocab_size", "initializer_range", "layer_norm_eps", "pad_token_id"]
        cfg = {"arch": "bert-tiny-pruned", "source": args.bert_name,
               "bert_config": {k: getattr(enc.bert.config, k) for k in keys if hasattr(enc.bert.config, k)}}
    model = NegSplit(enc).to(device)
    print(f"vocabulary: {tok.size} tokens | NegSplit parameters: {n_params(model)/1e6:.3f}M (encoder {n_params(enc)/1e6:.3f}M)")

    ex_tr = build_examples(tr, tok)
    steps = args.epochs * ((len(ex_tr) + args.batch_size - 1) // args.batch_size)
    warm = max(1, int(0.06 * steps))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    ce = nn.CrossEntropyLoss(ignore_index=-100)

    best, log, t0 = -1.0, [], time.time()
    pad = tok.pad_id
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(ex_tr)
        tot = 0.0
        for i in range(0, len(ex_tr), args.batch_size):
            ids, mask, neg, obj, route, typ = [t.to(device) for t in collate(ex_tr[i:i + args.batch_size], pad)]
            nl, ol, rl, tl = model(ids, mask)
            loss = (ce(nl.reshape(-1, 3), neg.reshape(-1)) + ce(ol.reshape(-1, 3), obj.reshape(-1))
                    + ce(rl, route) + ce(tl, typ))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        m, _ = evaluate(model, tok, dv, device)
        mh, _ = evaluate(model, tok, ho, device)
        # dev saturates to ~1.0 within a couple of epochs (see chat), so selecting on dev alone picks close
        # to an arbitrary later epoch by floating-point noise -- held-out patterns are the metric that
        # actually varies meaningfully epoch to epoch and is what "best" should mean here.
        keys = ("route_acc", "hybrid_negated_em", "obj_em", "type_acc")
        score = sum(m.get(k, 0) for k in keys) + sum(mh.get(k, 0) for k in keys)
        print(f"epoch {ep:2d} loss={tot/max(1,len(ex_tr)/args.batch_size):.4f} | dev route={m['route_acc']:.4f} "
              f"type={m.get('type_acc', 0):.4f} neg_em={m.get('hybrid_negated_em', 0):.4f} obj_em={m.get('obj_em', 0):.4f} "
              f"cf_em={m.get('counterfactual_em', 0):.4f} | held-out patterns route={mh['route_acc']:.4f} "
              f"type={mh.get('type_acc', 0):.4f} neg_em={mh.get('hybrid_negated_em', 0):.4f} "
              f"obj_em={mh.get('obj_em', 0):.4f} ({time.time()-t0:.0f}s)")
        log.append({"epoch": ep, "dev": m, "heldout": mh})
        if score > best:
            best = score
            save_negsplit(model, tok, str(out), {**cfg, "train_rows": len(tr), "dev": m, "heldout": mh, "lr": lr})
    json.dump(log, open(out / "train_log.json", "w"), indent=1)
    print(f"\nSaved best checkpoint to {out} ({n_params(model)/1e6:.3f}M parameters)")
    from negsplit import load_negsplit
    best_model, best_tok = load_negsplit(str(out), device)
    for name, d in (("dev", dv), ("held-out patterns", ho)):
        m, _ = evaluate(best_model, best_tok, d, device)
        print(f"FINAL {name}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
