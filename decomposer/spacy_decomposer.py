"""
spacy_decomposer.py

Rule-based decomposer using spaCy's dependency parse to locate and excise
the negation clause -- ZERO training data, ZERO train/deployment
distribution mismatch risk by construction (the failure mode that just
regressed the DeBERTa+LLM-generated-data approach: 98.35% on a synthetic
dev set, but WORSE than the original decomposer on real COCO.csv --
mean F1 0.52 vs 0.72, real-content-loss rate 57.9% vs 39.1%). A rule
system can't overfit a synthetic generation distribution because there
isn't one to overfit to -- it generalizes by grammatical structure.

ALGORITHM
---------
For each hybrid caption:
  1. Parse with spaCy's dependency parser.
  2. Find negation CUES: tokens matching NEGATORS (word list) OR spaCy's
     own dep_=="neg" tag (catches "not"/"n't" reliably; word-list catches
     "no"/"without"/"lacks"/etc. that spaCy doesn't tag as dep_="neg").
  3. If multiple cues exist, PREFER the one whose clause actually mentions
     a listed negative_object (via mentions(), same substring-match logic
     infer.py already uses) -- disambiguates which negation is the
     "real" one when a caption happens to contain more than one cue.
  4. Walk UP the dependency tree from the chosen cue to the nearest
     CLAUSE-BOUNDARY ancestor (dep_ in {ROOT, conj, advcl, ccomp,
     parataxis, relcl} -- standard clause-head labels in the Universal
     Dependencies scheme spaCy follows).
  5. Take that clause head's SUBTREE (all its dependents) as the
     candidate negation span; compute the min/max character offsets it
     covers in the original string.
  6. Excise that span via postprocess.to_a_text -- REUSES the exact same
     snap_to_words/strip_glue cleanup the DeBERTa pipeline already had.

KNOWN LIMITATIONS (stated up front): coordination ambiguity ("but"/"and"
scope) and long-distance dependencies are genuinely hard, unsolved
problems for dependency parsers in general, not a defect specific to
this implementation -- "Seeing What's Not There"'s own Limitations
section flags exactly this. Non-projective/discontinuous subtrees (rare
in English) can produce a non-contiguous span, which is why the span is
computed as [min_char, max_char] over the subtree rather than assuming
contiguity, and validated before use.

Usage:
  python spacy_decomposer.py --hybrid COCO.csv --original COCO-original.csv \
      --out-csv COCO_atext_spacy.csv --detail-csv atext_detail_spacy.csv \
      --spacy-model en_core_web_trf
"""
import argparse
import ast
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, ".")
try:
    from postprocess import to_a_text
except ImportError:
    sys.exit("Could not import postprocess.to_a_text -- run this from the "
             "decomposer/ directory, or add it to sys.path.")

NEGATORS = {
    "no", "not", "none", "nobody", "nothing", "never", "without", "nowhere",
    "neither", "nor", "lack", "lacking", "absent", "devoid", "missing",
}
STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "and", "or", "is",
       "are", "was", "were", "be", "with", "for", "this", "that", "it", "its"}
CLAUSE_BOUNDARY_DEPS = {"ROOT", "conj", "advcl", "ccomp", "parataxis", "relcl"}

# Identical to infer.py's GARBAGE_PAT -- LLM refusal/meta-commentary that
# occasionally leaks through as the HYBRID caption itself, not something
# the decomposer produces. Ported over after real evidence it matters:
# "This caption is incorrect, so I will rephrase..." and similar refusal
# text showed up unfiltered in spacy_decomposer's own worst-F1 rows
# against real COCO.csv (see conversation) -- this was in infer.py from
# the start but got missed when the QC logic was ported to this script.
GARBAGE_PAT = re.compile(
    r"cannot be rephrased|can'?t be rephrased|self-contradictory|"
    r"logical contradiction|please provide|please correct|"
    r"your (turn|answer|rephrased)|answer here|waiting for your|"
    r"note:?\s*this caption|this (?:caption )?is incorrect|not clear,?\s*so|"
    r"^\(|^-\s*\[|^none$|^not provided$",
    re.I,
)


def is_garbage(text):
    return bool(GARBAGE_PAT.search(str(text).strip()))


def parse_list(v):
    return v if isinstance(v, list) else ast.literal_eval(v)


def words(s):
    return re.findall(r"[a-z']+", str(s).lower())


def content(s):
    return [w for w in words(s) if w not in STOP]


def token_f1(a, b):
    ca, cb = content(a), content(b)
    if not ca or not cb:
        return 0.0
    inter = sum(min(ca.count(w), cb.count(w)) for w in set(ca) & set(cb))
    if not inter:
        return 0.0
    p, r = inter / len(ca), inter / len(cb)
    return 2 * p * r / (p + r)


def mentions(text, obj):
    toks = set(words(text))
    head_words = re.findall(r"[a-z]+", str(obj).lower())
    if not head_words:
        return False
    head = head_words[-1]
    return head in toks or head.rstrip("s") in toks or head + "s" in toks


def find_negation_cues(doc):
    return [tok for tok in doc
           if tok.text.lower() in NEGATORS or tok.dep_ == "neg"]


def find_clause_head(cue):
    """Walk up from the cue, stopping at the first clause-boundary OR
    prepositional ancestor -- a "prep" ancestor found during the walk
    (not just when the cue itself is one) means the cue is nested inside
    a self-contained prepositional phrase ("with no person in sight"),
    which should be treated as its own unit rather than walked past all
    the way to ROOT."""
    node = cue
    seen = set()
    while node.dep_ not in CLAUSE_BOUNDARY_DEPS and node.dep_ != "prep" and node.head != node:
        if id(node) in seen:
            break
        seen.add(id(node))
        node = node.head
    return node


def clause_char_span(cue):
    """
    Strategy depends on where the walk-up from the cue lands -- discovered
    necessary by testing against real examples (see module docstring/
    conversation): a single "walk up to clause boundary, take the whole
    subtree" rule fails in two different, common ways.

    1. PREPOSITIONAL: the cue itself is a preposition ("without a
       backpack in sight"), OR find_clause_head's walk lands on a
       prepositional ancestor before reaching a true clause boundary
       ("with no person in sight" -- "with" governs the whole phrase).
       Either way, that preposition's own subtree already IS the
       self-contained negation phrase -- walking further up overshoots
       into unrelated preceding content.

    2. CLAUSE-BOUNDARY: the walk lands on ROOT/conj/etc. Taking that
       head's FULL subtree is wrong when a coordinate clause is attached
       via "conj" (ROOT's subtree in spaCy spans the ENTIRE sentence,
       coordinate clauses included) -- so any conj child NOT containing
       the cue itself is explicitly excluded, along with its "cc" token.
    """
    if cue.pos_ == "ADP" or cue.dep_ == "prep":
        head = cue
    else:
        head = find_clause_head(cue)

    if head.dep_ == "prep" or head.pos_ == "ADP":
        subtree = list(head.subtree)
        if not subtree:
            return None
        start = min(t.idx for t in subtree)
        end = max(t.idx + len(t.text) for t in subtree)
        return start, end

    subtree_tokens = set(head.subtree)
    for child in head.children:
        if child.dep_ == "conj" and cue not in set(child.subtree):
            subtree_tokens -= set(child.subtree)
    for child in head.children:
        if child.dep_ == "cc":
            still_has_conj = any(
                c.dep_ == "conj" and c in subtree_tokens for c in head.children)
            if not still_has_conj:
                subtree_tokens.discard(child)

    if not subtree_tokens:
        return None
    start = min(t.idx for t in subtree_tokens)
    end = max(t.idx + len(t.text) for t in subtree_tokens)
    return start, end


def decompose(doc, negative_objects, min_span_words=2, max_span_frac=0.85):
    text = doc.text
    cues = find_negation_cues(doc)
    if not cues:
        return text, None, "no_negation"

    best_cue, best_span = None, None
    for cue in cues:
        span = clause_char_span(cue)
        if span is None:
            continue
        span_text = text[span[0]:span[1]]
        if negative_objects and any(mentions(span_text, o) for o in negative_objects):
            best_cue, best_span = cue, span
            break
        if best_span is None:
            best_cue, best_span = cue, span

    if best_span is None:
        return text, None, "no_valid_span"

    start, end = best_span
    span_words = words(text[start:end])
    if len(span_words) < min_span_words:
        return text, None, "span_too_short"
    total_words = len(words(text))
    if total_words and len(span_words) / total_words > max_span_frac:
        return text, None, "span_too_large"

    a_text = to_a_text(text, start, end)
    return a_text, text[start:end], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default="COCO.csv")
    ap.add_argument("--original", default=None,
                    help="EVAL-ONLY, same convention as infer.py")
    ap.add_argument("--out-csv", default="COCO_atext_spacy.csv")
    ap.add_argument("--detail-csv", default="atext_detail_spacy.csv")
    ap.add_argument("--spacy-model", default="en_core_web_trf",
                    help="en_core_web_trf (transformer, more accurate, "
                        "slower) or en_core_web_sm (fast, no GPU needed)")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    import spacy
    print(f"Loading spaCy model: {args.spacy_model}")
    try:
        nlp = spacy.load(args.spacy_model)
    except OSError:
        sys.exit(f"spaCy model '{args.spacy_model}' not installed. Run:\n"
                 f"  python -m spacy download {args.spacy_model}")

    df = pd.read_csv(args.hybrid)
    rows = []
    for _, r in df.iterrows():
        negs = parse_list(r["negative_objects"])
        for idx, cap in enumerate(parse_list(r["captions"])):
            rows.append({"image_id": int(r["image_id"]), "caption_idx": idx,
                        "hybrid": str(cap), "negative_objects": negs})
    print(f"{len(rows)} captions over {len(df)} images")

    texts = [r["hybrid"] for r in rows]
    print("Parsing with spaCy (this is the slow step, especially with "
          "en_core_web_trf)")
    docs = list(tqdm(nlp.pipe(texts, batch_size=args.batch_size), total=len(texts)))

    n_garbage = 0
    for r, doc in zip(rows, docs):
        if is_garbage(r["hybrid"]):
            r["a_text"] = ""
            r["span"] = ""
            r["reason"] = "garbage"
            n_garbage += 1
            continue
        a_text, span, reason = decompose(doc, r["negative_objects"])
        if is_garbage(a_text):  # decompose's own output can echo garbage too
            a_text, reason = "", "garbage"
            n_garbage += 1
        r["a_text"] = a_text
        r["span"] = span or ""
        r["reason"] = reason
    if n_garbage:
        print(f"\n  [GARBAGE] {n_garbage} rows flagged as LLM refusal/"
              f"meta-commentary and emptied ({n_garbage/len(rows)*100:.3f}%)")

    for r in rows:
        a = r["a_text"]
        r["negator_survived"] = bool(set(words(a)) & NEGATORS)
        r["object_leaked"] = any(mentions(a, o) for o in r["negative_objects"])
        r["is_empty"] = not a.strip()
        r["shrink"] = len(content(a)) / max(len(content(r["hybrid"])), 1)

    det = pd.DataFrame(rows)
    print("\n" + "=" * 58)
    print("REFERENCE-FREE QC")
    print("=" * 58)
    print(f"  is_garbage (LLM refusal)   : "
          f"{(det.reason == 'garbage').mean()*100:6.2f}%")
    print(f"  no negation cue found      : "
          f"{(det.reason == 'no_negation').mean()*100:6.2f}%")
    print(f"  span rejected (too short/large): "
          f"{det.reason.isin(['span_too_short', 'span_too_large']).mean()*100:6.2f}%")
    print(f"  negator survived in a_text : {det.negator_survived.mean()*100:6.2f}%")
    print(f"  negated object leaked      : {det.object_leaked.mean()*100:6.2f}%")
    print(f"  empty a_text               : {det.is_empty.mean()*100:6.2f}%")
    print(f"  clean on all                : "
          f"{(~(det.negator_survived | det.object_leaked | det.is_empty)).mean()*100:6.2f}%")
    print(f"  content words kept (median): {det.shrink.median():6.3f}")

    if args.original:
        orig = pd.read_csv(args.original)
        by_img = {int(r["image_id"]): parse_list(r["captions"]) for _, r in orig.iterrows()}
        grouped = defaultdict(list)
        for k, c in enumerate(rows):
            grouped[c["image_id"]].append(k)

        f1s = []
        for iid, idxs in grouped.items():
            if iid not in by_img:
                continue
            originals = by_img[iid]
            hybrids = [rows[k]["hybrid"] for k in idxs]
            if len(originals) == len(hybrids):
                pairs = {i: i for i in range(len(originals))}
            else:
                cost = np.array([[token_f1(h, o) for o in originals] for h in hybrids])
                pairs, used = {}, set()
                flat = sorted(((cost[i, j], i, j) for i in range(cost.shape[0])
                             for j in range(cost.shape[1])), reverse=True)
                for _, i, j in flat:
                    if i not in pairs and j not in used:
                        pairs[i] = j
                        used.add(j)
            for n, k in enumerate(idxs):
                j = pairs.get(n)
                if j is not None and j < len(originals):
                    rows[k]["f1_vs_original"] = token_f1(rows[k]["a_text"], originals[j])
                    f1s.append(rows[k]["f1_vs_original"])
        print("\n" + "=" * 58)
        print("AGAINST COCO-original (EVAL-ONLY, token F1)")
        print("=" * 58)
        print(f"  a_text vs original: mean={np.mean(f1s):.4f}  "
              f"median={np.median(f1s):.4f}")
        det = pd.DataFrame(rows)

    det.to_csv(args.detail_csv, index=False)

    a_by_img = defaultdict(dict)
    for c in rows:
        a_by_img[c["image_id"]][c["caption_idx"]] = c["a_text"]
    out = df.copy()
    out["captions"] = [
        str([a_by_img[int(r["image_id"])][i]
             for i in sorted(a_by_img[int(r["image_id"])])])
        for _, r in df.iterrows()
    ]
    out.to_csv(args.out_csv, index=False)

    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.detail_csv}")
    print("\nNext: compare directly against the DeBERTa runs using the "
          "SAME scripts (no changes needed):")
    print(f"  python 10_compare_to_original.py --atext {args.out_csv} "
          f"--original COCO-original.csv")


if __name__ == "__main__":
    main()