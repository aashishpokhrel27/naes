"""
NegSplit -- a small (< 5M parameters), text-only negation parser.

Input: one caption / query string. Output:

    affirmed        the caption with the negated span cut out          "An image of a cat"
    negated         the cue and its scope, to the end of the clause    ", but not a dog"
    neg_obj         the scope after the cue (what is denied)           "a dog"   /  "a shirt look back"
    counterfactual  affirmed + the negated span with its negation      "An image of a cat and a dog."
                    flipped by a fixed rewrite (without->with, but->and, no->a, not dropped)
    predicate       True if content survives in the affirmed part      True
    route           positive (no negation) | hybrid | bare negation

Predicate presence decides the route: a negation whose affirmed part still carries content is a hybrid
(True); a negation with nothing affirmed left is a bare negation (False). No word-count rule and no
lexical/regex rules are used at inference.

Model: one shared encoder and three heads
    neg_head   token BIO   the negated span
    obj_head   token BIO   the denied noun phrase (inside the negated span)
    route_head sequence    positive / hybrid / bare   (mean-pooled encoder states)

Two interchangeable encoders:
    scratch            small transformer trained from scratch on a word-level vocabulary
    bert-tiny-pruned   pretrained BERT-tiny with its vocabulary pruned to the words we use
"""
import json
import os
import re
import sys
from collections import Counter

import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "decomposer"))
from postprocess import snap_to_words, to_a_text  # noqa: E402  (shared span cleanup)

ROUTES = ["positive", "hybrid", "bare"]
TYPES = ["none", "existence", "attribute", "action", "relation", "part_state"]   # auxiliary head: which kind of negation (validation step, see chat -- not yet used by compose_counterfactual)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")
PAD, UNK, CLS, SEP = "<pad>", "<unk>", "<cls>", "<sep>"
MAX_LEN = 64
VOWELS = set("aeiou")


# ---------------------------------------------------------------- tokenizers
class WordTokenizer:
    """Lower-cased word/punctuation tokens with character offsets (specials get offset (0, 0))."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.kind = "word"

    @classmethod
    def build(cls, texts, max_size=12000, min_count=2):
        c = Counter(t.lower() for s in texts for t in WORD_RE.findall(str(s)))
        vocab = {PAD: 0, UNK: 1, CLS: 2, SEP: 3}
        for w, n in c.most_common(max_size - len(vocab)):
            if n >= min_count:
                vocab[w] = len(vocab)
        return cls(vocab)

    def __call__(self, caps, max_length=MAX_LEN, **_):
        if isinstance(caps, str):
            caps = [caps]
        rows, offs = [], []
        for cap in caps:
            toks = [(m.group(0).lower(), m.start(), m.end()) for m in WORD_RE.finditer(cap)][: max_length - 2]
            rows.append([self.vocab[CLS]] + [self.vocab.get(t, self.vocab[UNK]) for t, _, _ in toks] + [self.vocab[SEP]])
            offs.append([(0, 0)] + [(s, e) for _, s, e in toks] + [(0, 0)])
        L = max(len(r) for r in rows)
        ids = torch.zeros(len(caps), L, dtype=torch.long)
        mask = torch.zeros(len(caps), L, dtype=torch.long)
        off = torch.zeros(len(caps), L, 2, dtype=torch.long)
        for i, (r, o) in enumerate(zip(rows, offs)):
            ids[i, :len(r)], mask[i, :len(r)], off[i, :len(o)] = torch.tensor(r), 1, torch.tensor(o)
        return {"input_ids": ids, "attention_mask": mask, "offset_mapping": off}

    def save(self, d):
        json.dump({"kind": "word", "vocab": self.vocab}, open(os.path.join(d, "tokenizer.json"), "w"))

    @property
    def size(self):
        return len(self.vocab)

    pad_id = 0


class PrunedWordPiece:
    """BERT WordPiece tokenizer with ids remapped onto a pruned vocabulary (others -> [UNK])."""

    def __init__(self, base_dir, keep_ids):
        from transformers import AutoTokenizer
        self.kind = "wordpiece_pruned"
        self.base = AutoTokenizer.from_pretrained(base_dir)
        self.base_dir = base_dir
        self.keep_ids = list(keep_ids)
        self.lookup = torch.full((len(self.base),), self.keep_ids.index(self.base.unk_token_id), dtype=torch.long)
        self.lookup[torch.tensor(self.keep_ids)] = torch.arange(len(self.keep_ids))
        self.pad_id = self.keep_ids.index(self.base.pad_token_id)

    @classmethod
    def build(cls, base_name, texts, max_size=12000, work_dir="."):
        from transformers import AutoTokenizer
        base = AutoTokenizer.from_pretrained(base_name)
        os.makedirs(work_dir, exist_ok=True)
        base_dir = os.path.join(work_dir, "base_tokenizer")
        base.save_pretrained(base_dir)
        c = Counter()
        for i in range(0, len(texts), 4096):
            for ids in base([str(t) for t in texts[i:i + 4096]], add_special_tokens=False)["input_ids"]:
                c.update(ids)
        keep = sorted({base.pad_token_id, base.unk_token_id, base.cls_token_id, base.sep_token_id})
        for tid, _ in c.most_common(max_size):
            if tid not in keep and len(keep) < max_size:
                keep.append(tid)
        return cls(base_dir, sorted(keep))

    def __call__(self, caps, max_length=MAX_LEN, **_):
        if isinstance(caps, str):
            caps = [caps]
        enc = self.base(list(caps), return_offsets_mapping=True, truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt")
        return {"input_ids": self.lookup[enc["input_ids"]], "attention_mask": enc["attention_mask"],
                "offset_mapping": enc["offset_mapping"]}

    def save(self, d):
        json.dump({"kind": "wordpiece_pruned", "keep_ids": self.keep_ids}, open(os.path.join(d, "tokenizer.json"), "w"))

    @property
    def size(self):
        return len(self.keep_ids)


def load_tokenizer(d):
    meta = json.load(open(os.path.join(d, "tokenizer.json")))
    if meta["kind"] == "word":
        return WordTokenizer(meta["vocab"])
    return PrunedWordPiece(os.path.join(d, "base_tokenizer"), meta["keep_ids"])


# ------------------------------------------------------------------ encoders
class SmallTransformer(nn.Module):
    def __init__(self, vocab, d=128, layers=3, heads=4, ff=256, max_len=MAX_LEN, dropout=0.1):
        super().__init__()
        self.hidden = d
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask):
        L = input_ids.shape[1]
        x = self.emb(input_ids) + self.pos(torch.arange(L, device=input_ids.device))[None]
        return self.ln(self.enc(x, src_key_padding_mask=(attention_mask == 0)))


class PrunedBert(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.hidden = bert.config.hidden_size

    def forward(self, input_ids, attention_mask):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def build_pruned_bert(base_name, keep_ids):
    from transformers import BertModel
    bert = BertModel.from_pretrained(base_name, add_pooling_layer=False)
    old = bert.embeddings.word_embeddings.weight.data
    new = nn.Embedding(len(keep_ids), old.shape[1])
    new.weight.data = old[torch.tensor(keep_ids)].clone()
    bert.embeddings.word_embeddings = new
    bert.config.vocab_size = len(keep_ids)
    return PrunedBert(bert)


class NegSplit(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.enc = encoder
        self.drop = nn.Dropout(0.1)
        self.neg_head = nn.Linear(encoder.hidden, 3)
        self.obj_head = nn.Linear(encoder.hidden, 3)
        self.route_head = nn.Linear(encoder.hidden, len(ROUTES))
        self.type_head = nn.Linear(encoder.hidden, len(TYPES))

    def forward(self, input_ids, attention_mask):
        H = self.drop(self.enc(input_ids, attention_mask))
        m = attention_mask.unsqueeze(-1).float()
        pooled = (H * m).sum(1) / m.sum(1).clamp(min=1.0)          # mean over all real tokens
        return self.neg_head(H), self.obj_head(H), self.route_head(pooled), self.type_head(pooled)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def save_negsplit(model, tok, out_dir, cfg):
    os.makedirs(out_dir, exist_ok=True)
    tok.save(out_dir)
    if tok.kind == "wordpiece_pruned":
        import shutil
        dst = os.path.join(out_dir, "base_tokenizer")
        if os.path.abspath(tok.base_dir) != os.path.abspath(dst):
            shutil.copytree(tok.base_dir, dst, dirs_exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "negsplit.pt"))
    json.dump({**cfg, "model": "NegSplit", "n_params": n_params(model)},
              open(os.path.join(out_dir, "negsplit_meta.json"), "w"), indent=1)


def load_negsplit(path, device="cpu"):
    cfg = json.load(open(os.path.join(path, "negsplit_meta.json")))
    tok = load_tokenizer(path)
    if cfg["arch"] == "scratch":
        enc = SmallTransformer(tok.size, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"])
    else:
        from transformers import BertConfig, BertModel
        enc = PrunedBert(BertModel(BertConfig(**cfg["bert_config"]), add_pooling_layer=False))
    model = NegSplit(enc)
    missing, unexpected = model.load_state_dict(
        torch.load(os.path.join(path, "negsplit.pt"), map_location="cpu"), strict=False)
    model.type_head_trained = not any("type_head" in m for m in missing)
    if missing:            # older checkpoints saved before type_head existed: it loads randomly initialised,
        print(f"  [load_negsplit] {path}: no weights for {missing} (older checkpoint) -- randomly initialised, "
              f"its neg_type output is meaningless for this checkpoint -- parse_captions forces neg_type='none' "
              f"for it, so compose_counterfactual's attribute-fronting branch never fires on it")
    assert not unexpected, unexpected
    return model.eval().to(device), tok


# ------------------------------------------------------------------ decoding
def best_run(pred, valid):
    """Longest contiguous non-O run, preferring runs that start with B. Returns [i, j] (inclusive) or None."""
    runs, cur = [], None
    for i, (p, v) in enumerate(zip(pred, valid)):
        if not v or p == 0:
            if cur:
                runs.append(cur)
                cur = None
            continue
        if p == 1 or cur is None:
            if cur:
                runs.append(cur)
            cur = [i, i]
        else:
            cur[1] = i
    if cur:
        runs.append(cur)
    if not runs:
        return None
    pool = [r for r in runs if pred[r[0]] == 1] or runs
    return max(pool, key=lambda r: r[1] - r[0])


SWAP = {"without": "with", "sans": "with", "minus": "with", "but": "and", "however": "and", "though": "and",
        "while": "and", "whereas": "and", "lacks": "has", "lack": "have", "lacking": "having"}
CONTRACTED = {"isn't": "is", "aren't": "are", "wasn't": "was", "weren't": "were", "hasn't": "has",
              "haven't": "have", "can't": "can", "won't": "will", "couldn't": "could", "wouldn't": "would",
              "shouldn't": "should"}
THIRD = {"include": "includes", "contain": "contains", "feature": "features", "show": "shows", "have": "has",
         "depict": "depicts", "display": "displays", "capture": "captures", "hold": "holds", "wear": "wears",
         "carry": "carries", "see": "sees", "look": "looks", "face": "faces", "stand": "stands", "sit": "sits"}
UNSUPPORTED = {"none", "never", "nowhere", "neither", "nor", "absent", "absence", "devoid",
               "void", "empty", "missing", "misses", "cannot", "unoccupied", "free"}
PRONOUNS = {"nobody": "somebody", "nothing": "something", "noone": "someone"}
TOK = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


def rewrite_negation(negated):
    """Affirmative counterpart of a negated span by a fixed token rewrite. None when it cannot be done safely."""
    toks = TOK.findall(negated)
    out, i, third = [], 0, False
    while i < len(toks):
        w = toks[i]
        lw = w.lower()
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if lw in UNSUPPORTED:
            return None
        if lw in ("does", "do", "did") and nxt.lower() == "not":
            third = lw == "does"
            i += 2
            continue
        if lw == "doesn't":
            third = True
        elif lw in ("don't", "didn't"):
            pass
        elif lw in CONTRACTED:
            out.append(CONTRACTED[lw])
        elif lw == "not":
            pass
        elif lw in PRONOUNS:
            out.append(PRONOUNS[lw])
        elif lw == "no":
            if nxt.lower() == "one":                       # "no one" -> "someone"
                out.append("someone")
                i += 2
                continue
            if not re.match(r"[A-Za-z]", nxt or ""):       # "no . 35", "no 217": not a determiner
                return None
            if not (nxt.lower().endswith("s") and not nxt.lower().endswith(("ss", "us"))):
                out.append("an" if nxt[0].lower() in VOWELS else "a")
        elif lw in SWAP:
            out.append(SWAP[lw])
        elif third and lw in THIRD:
            out.append(THIRD[lw])
            third = False
        else:
            out.append(w)
        i += 1
    while out and not re.match(r"[A-Za-z0-9]", out[0]):        # drop leading punctuation (", but not" -> "and")
        out.pop(0)
    text = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(out)).strip()
    if not text or any(x.lower() in ("no", "not") for x in TOK.findall(text)):
        return None
    return text


_ENTITY_CUT = {"with", "that", "which", "who", "wearing", "holding", "in", "on", "at", "near",
              "next", "is", "are", "has", "having", "where", "whose", "for", "of", "by",
              "under", "over", "behind", "beside", "facing", "being", "to", "from", "between", "while"}
_DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "any", "some",
                "his", "her", "its", "their", "my", "our", "your"}
_COPULA_LEAD = {"is", "are", "was", "were", "that", "which", "who"}


def article(word):
    return "an" if word[:1].lower() in "aeiou" else "a"


def head_entity(affirmed):
    """Head noun of the affirmed part (adapted from the reference regex parser's head_entity_full in
    negrefcocog_final.py): the last content word before a preposition/participle/relative pronoun,
    determiners dropped. Used only for the attribute-type counterfactual template below."""
    first = affirmed.split(",", 1)[0]
    span = first if re.search(r"[a-z]{3,}", first.lower()) else affirmed   # "66 man, but not X" -> stop at the comma,
                                                                            # not "but"/whatever trails it (bug fix,
                                                                            # see chat: this step was missing before)
    toks = re.findall(r"[A-Za-z'-]+", span.lower())
    kept = []
    for t in toks:
        if kept and (t in _ENTITY_CUT or (t.endswith("ing") and len(t) > 4)):
            break
        kept.append(t)
    kept = [t for t in kept if t not in _DETERMINERS]
    return kept[-1] if kept else None


def compose_counterfactual(affirmed_raw, negated, neg_type=None, neg_obj=None):
    """affirmed part + the negated span with its negation flipped. 'a boy' + 'without a shirt look back'
    -> 'a boy with a shirt look back';  'An image of a cat' + ', but not a dog.' -> 'An image of a cat and a dog.'

    neg_type == "attribute": front the negated state word before the affirmed part's head noun instead of
    appending it, matching the reference regex parser's ATTRIBUTE template -- 'a pillow' + 'not red' ->
    'a red pillow', not 'a pillow red' (what the generic rewrite below would give). Needs neg_obj (already
    predicted separately) as the clean state word/phrase, and a head noun from affirmed_raw.

    Known limitation (see chat): subj:whose / subj:that training patterns ("whose handle is not showing") are
    also labelled "attribute" for the classifier, but there neg_obj is a PART NAME, not a state word, so this
    template will misfire on them ('a handle entity' instead of something like 'entity with a visible handle').
    Left as-is for now; splitting "attribute" into a separate part-state class is the natural next step if
    evaluation shows this costs more than it gains."""
    a = affirmed_raw.strip().rstrip(".")
    ends_period = (negated or "").strip().endswith(".")
    if neg_type == "attribute" and neg_obj:
        ent = head_entity(a) if a else None
        if ent:
            toks = neg_obj.split()
            while len(toks) > 1 and toks[0].lower() in _COPULA_LEAD:
                toks = toks[1:]
            attr = " ".join(toks)
            # the template assumes a short adjective ("red", "fully visible"); neg_obj is sometimes instead a
            # verb-phrase/passive fragment ("being held", "been eaten yet") that this word order breaks --
            # fall through to the generic rewrite for those instead of fronting them (see chat)
            if attr and len(toks) <= 2 and toks[0].lower() not in ("being", "been"):
                return f"{article(attr)} {attr} {ent}" + ("." if ends_period else "")
    rw = rewrite_negation(negated or "")
    if not a or not rw or len(rw.split()) < 2:
        return ""
    return f"{a} {rw.rstrip('.')}" + ("." if ends_period else "")


def affirmed_raw(cap, s, e):
    """The caption with [s, e) cut out and the orphaned glue removed, original casing kept."""
    from postprocess import strip_glue
    s, e = snap_to_words(cap, s, e)
    return strip_glue(cap[:s] + cap[e:])


@torch.no_grad()
def parse_captions(captions, model, tok, device="cpu", batch_size=256, show_progress=True):
    out = []
    for s in tqdm(range(0, len(captions), batch_size), desc="  negsplit", leave=True, disable=not show_progress):
        chunk = list(captions[s:s + batch_size])
        enc = tok(chunk)
        offs = enc["offset_mapping"]
        nl, ol, rl, tl = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        npred, opred = nl.argmax(-1).cpu().tolist(), ol.argmax(-1).cpu().tolist()
        rpred, tpred = rl.argmax(-1).cpu().tolist(), tl.argmax(-1).cpu().tolist()
        type_trained = getattr(model, "type_head_trained", True)
        for j, cap in enumerate(chunk):
            o = [tuple(x) for x in offs[j].tolist()]
            valid = [a != b for a, b in o]
            route = ROUTES[rpred[j]]
            neg_type = TYPES[tpred[j]] if type_trained else "none"
            rec = {"caption": cap, "route": route, "predicate": route != "bare", "affirmed": cap, "affirmed_raw": cap,
                   "negated": None, "neg_obj": None, "counterfactual": "", "span": None, "neg_type": neg_type}
            vidx = [i for i, v in enumerate(valid) if v]
            if route == "positive" or not vidx:
                out.append(rec)
                continue
            if route == "bare":
                span_tok = [vidx[0], vidx[-1]]                      # the whole caption is the negation
            else:
                span_tok = best_run(npred[j], valid)
                if span_tok is None:                                # router said hybrid but no clause found
                    rec["route"], rec["predicate"] = "positive", True
                    out.append(rec)
                    continue
            cs, ce = o[span_tok[0]][0], o[span_tok[1]][1]
            bs, be = snap_to_words(cap, cs, ce)
            rec["span"] = (cs, ce)
            rec["negated"] = cap[bs:be]
            rec["affirmed"] = "" if route == "bare" else to_a_text(cap, cs, ce)
            rec["affirmed_raw"] = "" if route == "bare" else affirmed_raw(cap, cs, ce)
            ovalid = [v and span_tok[0] <= i <= span_tok[1] for i, v in enumerate(valid)]
            orun = best_run(opred[j], ovalid)
            if orun is not None:
                ps, pe = snap_to_words(cap, o[orun[0]][0], o[orun[1]][1])
                rec["neg_obj"] = cap[ps:pe].strip(" ,.;:").lower() or None
            rec["counterfactual"] = (compose_counterfactual(rec["affirmed_raw"], rec["negated"],
                                                              rec["neg_type"], rec["neg_obj"])
                                     if route == "hybrid" else "")
            out.append(rec)
    return out
