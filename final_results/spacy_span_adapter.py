"""Drop-in replacement for the (HF tokenizer, HF QA model) pair used by the
decomposer, backed by the rule-based spaCy decomposer (no training).

Every script that decomposes captions calls
    tok(caps, return_offsets_mapping=True, ...)  and  model(**enc) -> start/end logits
and then decodes a span with decomposer_common.decode_span. This adapter
produces exactly that interface: the "tokenizer" splits on whitespace, runs
spaCy on each caption, and marks the start/end word of the predicted negated
clause; the "model" turns the marks into one-hot start/end logits. The
downstream code (lexical cascade, >=3-word predicate rule, rule overrides,
periphrastic overrides) is therefore IDENTICAL for every decomposer, and only
the span predictor differs.

The spaCy decomposer is run WITHOUT the benchmark's negative_objects
annotation (negative_objects=None), so it is annotation-free like the
fine-tuned model.

Usage inside a script:
    from spacy_span_adapter import load_spacy_span_decomposer
    tok, model = load_spacy_span_decomposer("en_core_web_sm", args.decomposer_dir)
"""
import importlib.util
import os
import re
from types import SimpleNamespace

import torch

# words and single punctuation marks, as separate tokens (same as the parser's own tokenizer), so a span that starts at
# a comma is not widened to the previous word ("chair," is NOT one token)
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


class _Model:
    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids, attention_mask=None, **_):
        # input_ids carries flags: 1 = span-start word, 2 = span-end word
        flags = input_ids.long()
        start = ((flags & 1) > 0).float() * 20.0 - 10.0
        end = ((flags & 2) > 0).float() * 20.0 - 10.0
        return SimpleNamespace(start_logits=start, end_logits=end)


class _Tokenizer:
    def __init__(self, nlp, spacy_mod):
        self.nlp, self.mod = nlp, spacy_mod

    def __call__(self, caps, return_offsets_mapping=True, truncation=True,
                 max_length=96, padding=True, return_tensors="pt"):
        if isinstance(caps, str):
            caps = [caps]
        docs = list(self.nlp.pipe(caps, batch_size=64))
        all_offs, all_flags = [], []
        for cap, doc in zip(caps, docs):
            words = [(m.start(), m.end()) for m in _WORD.finditer(cap)][: max_length - 2]
            offs = [(0, 0)] + words + [(0, 0)]          # [CLS] ... [SEP]
            flags = [0] * len(offs)
            a_text, b_text, status = self.mod.decompose(doc, None)
            span = None
            if status == "ok" and b_text:
                s = cap.find(b_text)
                if s >= 0:
                    span = (s, s + len(b_text))
            if span is None:
                flags[0] = 3                              # degenerate: (0,0) offsets
            else:
                idx = [i for i, (a, b) in enumerate(offs) if i and i < len(offs) - 1
                       and b > span[0] and a < span[1]]
                if not idx:
                    flags[0] = 3
                else:
                    flags[idx[0]] |= 1
                    flags[idx[-1]] |= 2
            all_offs.append(offs)
            all_flags.append(flags)
        L = max(len(o) for o in all_offs)
        ids = torch.zeros(len(caps), L, dtype=torch.long)
        mask = torch.zeros(len(caps), L, dtype=torch.long)
        offt = torch.zeros(len(caps), L, 2, dtype=torch.long)
        for i, (o, f) in enumerate(zip(all_offs, all_flags)):
            n = len(o)
            ids[i, :n] = torch.tensor(f)
            mask[i, :n] = 1
            offt[i, :n] = torch.tensor(o)
        return {"input_ids": ids, "attention_mask": mask, "offset_mapping": offt}


def load_spacy_span_decomposer(spacy_model, decomposer_dir):
    import sys
    import spacy
    dec_dir = os.path.abspath(decomposer_dir)
    if dec_dir not in sys.path:
        sys.path.insert(0, dec_dir)      # spacy_decomposer does `from postprocess import to_a_text`
    spec = importlib.util.spec_from_file_location(
        "spacy_decomposer", os.path.join(decomposer_dir, "spacy_decomposer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nlp = spacy.load(spacy_model)
    print(f"spaCy decomposer: {spacy_model} (rule-based clause excision; no training)")
    return _Tokenizer(nlp, mod), _Model()


# --------------------------------------------------------------------------------------
# NegSplit (negsplit/negsplit.py) as the span predictor / router.
# * span-only use (default): NegSplit's negated span becomes the one-hot start/end marks, so the existing
#   lexical cascade, rule overrides and predicate rule are applied around it unchanged.
# * routing use (--parser-routing): classify_rows_with_negsplit() takes route, affirmed part, negated span
#   and denied noun phrase straight from NegSplit; the lexical cascade, the rule overrides and the
#   three-word rule are not used.
# --------------------------------------------------------------------------------------
class _NegSplitTokenizer:
    def __init__(self, parser, ptok, device):
        self.parser, self.ptok, self.device = parser, ptok, device

    def __call__(self, caps, return_offsets_mapping=True, truncation=True,
                 max_length=96, padding=True, return_tensors="pt"):
        if isinstance(caps, str):
            caps = [caps]
        from negsplit import parse_captions
        parses = parse_captions(list(caps), self.parser, self.ptok, self.device)
        all_offs, all_flags = [], []
        for cap, pr in zip(caps, parses):
            words = [(m.start(), m.end()) for m in _WORD.finditer(cap)][: max_length - 2]
            offs = [(0, 0)] + words + [(0, 0)]
            flags = [0] * len(offs)
            span = pr["span"]
            idx = []
            if pr["route"] != "positive" and span is not None:
                idx = [i for i, (a, b) in enumerate(offs) if 0 < i < len(offs) - 1 and b > span[0] and a < span[1]]
            if not idx:
                flags[0] = 3
            else:
                flags[idx[0]] |= 1
                flags[idx[-1]] |= 2
            all_offs.append(offs)
            all_flags.append(flags)
        L = max(len(o) for o in all_offs)
        ids = torch.zeros(len(caps), L, dtype=torch.long)
        mask = torch.zeros(len(caps), L, dtype=torch.long)
        offt = torch.zeros(len(caps), L, 2, dtype=torch.long)
        for i, (o, f) in enumerate(zip(all_offs, all_flags)):
            n = len(o)
            ids[i, :n] = torch.tensor(f)
            mask[i, :n] = 1
            offt[i, :n] = torch.tensor(o)
        return {"input_ids": ids, "attention_mask": mask, "offset_mapping": offt}


def load_parser_span_decomposer(parser_dir, decomposer_dir=None, device="cpu"):
    import sys
    neg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "negsplit")
    if neg_dir not in sys.path:
        sys.path.insert(0, neg_dir)
    from negsplit import load_negsplit, n_params
    parser, ptok = load_negsplit(os.path.abspath(parser_dir), device)
    print(f"NegSplit: {parser_dir}  ({n_params(parser)/1e6:.3f}M parameters)")
    return _NegSplitTokenizer(parser, ptok, device), _Model()


def classify_rows_with_negsplit(rows, tokenizer):
    """Fill the fields the scoring scripts expect, from NegSplit's own route (no lexical cascade, no rule
    overrides, no word-count rule). positive -> positive_only; hybrid -> hybrid (a_text = affirmed part,
    b_text = negated span); bare -> pure_negative (a_text = b_text = the caption, as the rule path did)."""
    from negsplit import parse_captions
    parses = parse_captions([r["caption"] for r in rows], tokenizer.parser, tokenizer.ptok, tokenizer.device)
    n = {"positive_only": 0, "hybrid": 0, "pure_negative": 0}
    for r, p in zip(rows, parses):
        r["negsplit"] = p
        if p["route"] == "hybrid" and p["negated"]:
            r["caption_type"], r["a_text"], r["b_text"] = "hybrid", p["affirmed"], p["negated"]
        elif p["route"] == "bare":
            r["caption_type"], r["a_text"], r["b_text"] = "pure_negative", r["caption"], r["caption"]
        else:
            r["caption_type"], r["a_text"], r["b_text"] = "positive_only", r["caption"], None
        n[r["caption_type"]] += 1
    print(f"  NegSplit routing: positive_only={n['positive_only']}  hybrid={n['hybrid']}  "
          f"pure_negative={n['pure_negative']}  (no lexical cascade, no rule overrides, no word-count rule)")
    return rows
