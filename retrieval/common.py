"""
Shared library for the retrieval + repulsion pipeline.

Used by rotate_clip.py (base CLIP, laion2b_s34b_b79k) and rotate_negclip.py
(a local NegCLIP checkpoint). Both scripts import everything below rather
than defining it inline -- previously rotate_negclip.py imported most of
this FROM rotate_clip.py (a runnable script importing another runnable
script) and independently redefined ranks_of(); this module is the single
source instead.

  e_A  = mean of CLIP(template_i(caption)) over --a-templates, renormalised
  e_B  = mean of CLIP(template_i(negated object)) over --b-templates
  e*   = cos(phi)*e_A - sin(phi)*u,   u = unit(e_B - <e_A,e_B> e_A)

u is the in-plane direction orthogonal to e_A pointing toward e_B, so the
rotation stays inside span(e_A, e_B) and drives the angle to e_B from theta
to theta + phi. Positive phi = repulsion.
"""
import ast
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

import open_clip

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
B_TEMPLATE = "a photo of a {}"
A_TEMPLATES = ["{}", "a photo of {}", "a picture showing {}", "an image of {}"]
B_TEMPLATES = ["a photo of a {}", "a photo of the {}", "a picture of a {}",
               "an image of a {}", "a close-up photo of a {}",
               "a cropped photo of a {}", "a photo of one {}"]
PLURAL_ONLY = {"skis", "scissors"}
BATCH_TEXT = 256
BATCH_IMAGE_PER_GPU = 64
R_AT_K = [1, 5, 10]


def parse_list(v):
    return v if isinstance(v, list) else ast.literal_eval(v)


def words(s):
    return {w.lower() for w in re.findall(r"[a-zA-Z']+", str(s))}


def mentions(text, obj):
    """Head-noun match: 'dining table' -> 'table'. Handles simple plurals.
    A malformed obj with no alphabetic content (e.g. punctuation-only,
    numeric-only, or empty string -- rare but real LLM-generation
    artifacts, more likely to surface at larger data scale) cannot
    match anything by construction; return False rather than raising,
    since generate_negations.py's own filtering only checks
    truthiness/word-count, not that the object is actually alphabetic."""
    toks = words(text)
    head_words = re.findall(r"[a-z]+", obj.lower())
    if not head_words:
        return False
    head = head_words[-1]
    return head in toks or head.rstrip("s") in toks or head + "s" in toks


_NEG_CUES = ("no", "not", "without", "never", "nobody", "nothing", "neither",
             "nor", "cant", "cannot", "isnt", "arent", "doesnt", "dont")


def leftover_negation_cue(a_text):
    """
    Heuristic extraction-quality flag: True if the decomposed caption (A)
    still contains a negation-cue token after the DeBERTa span model
    stripped what it identified as the negation clause. A true positive
    here is a directly observable instance of the ~9pp recall gap reported
    in the paper (clipped/missed span) rather than an inferred one.

    Not authoritative -- "no wonder", "no doubt", etc. are false positives,
    and a caption can be under-clipped without any surviving cue word. Use
    as a cheap triage signal, not ground truth.
    """
    toks = words(a_text)
    stripped = {t.rstrip("'") for t in toks}
    return bool(stripped & set(_NEG_CUES)) or "n't" in a_text.lower()


def overlap(a, b):
    wa, wb = words(a), words(b)
    return 0.0 if not wa or not wb else 2 * len(wa & wb) / (len(wa) + len(wb))


def assign(cost):
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-cost)
        return dict(zip(r.tolist(), c.tolist()))
    except ImportError:
        pairs, used = {}, set()
        for i, j in np.dstack(np.unravel_index(
                np.argsort(-cost, axis=None), cost.shape))[0]:
            if int(i) not in pairs and int(j) not in used:
                pairs[int(i)] = int(j)
                used.add(int(j))
        return pairs


def build_queries(original_csv, hybrid_csv, pairing):
    """
    Queries come from original_csv, which holds the DeBERTa-decomposed
    positive span (A) per caption -- NOT a pass-through of clean captions.
    Extraction quality is therefore already baked into `caption` here; the
    negated object is separately read off the paired hybrid caption via
    string matching, so object-matching and extraction are two independent
    failure modes and get tagged separately (see `status` and
    `leftover_cue` below).
    """
    do, dh = pd.read_csv(original_csv), pd.read_csv(hybrid_csv)
    hyb = {int(r["image_id"]): (parse_list(r["captions"]),
                                parse_list(r["negative_objects"]))
           for _, r in dh.iterrows()}

    queries, id2path = [], {}
    stats = {"no_hybrid_row": 0, "no_object_found": 0,
             "identity_perm": 0, "images": 0, "multi_object": 0}

    for _, r in do.iterrows():
        iid = int(r["image_id"])
        id2path[iid] = r["filepath"]
        originals = parse_list(r["captions"])

        if iid not in hyb:
            stats["no_hybrid_row"] += 1
            for k, cap in enumerate(originals):
                queries.append({"image_id": iid, "caption_idx": k,
                                "caption": cap, "neg_object": None,
                                "status": "no_hybrid_row",
                                "leftover_cue": None,
                                "hybrid_caption": None})
            continue

        h_caps, neg_objs = hyb[iid]
        h_obj, h_status = [], []
        for hc in h_caps:
            found = [o for o in neg_objs if mentions(hc, o)]
            if len(found) > 1:
                stats["multi_object"] += 1
                h_status.append("multi_object")
            elif len(found) == 1:
                h_status.append("matched")
            else:
                h_status.append("no_object_found")
            h_obj.append(found[0] if found else None)

        if pairing == "positional":
            pairs = {k: k for k in range(min(len(originals), len(h_caps)))}
        else:
            cost = np.array([[overlap(oc, hc) for hc in h_caps]
                             for oc in originals])
            pairs = assign(cost)
            if len(pairs) == len(originals) and all(i == j for i, j in pairs.items()):
                stats["identity_perm"] += 1
        stats["images"] += 1

        for k, cap in enumerate(originals):
            j = pairs.get(k)
            obj = h_obj[j] if j is not None and j < len(h_obj) else None
            status = h_status[j] if j is not None and j < len(h_status) else "no_object_found"
            hybrid_caption = h_caps[j] if j is not None and j < len(h_caps) else None
            if obj is None and status == "matched":
                # defensive: shouldn't happen, but never silently mislabel
                status = "no_object_found"
            if obj is None:
                stats["no_object_found"] += 1
            queries.append({"image_id": iid, "caption_idx": k,
                            "caption": cap, "neg_object": obj,
                            "status": status,
                            "leftover_cue": leftover_negation_cue(cap),
                            "hybrid_caption": hybrid_caption})

    return queries, id2path, stats


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

class ImageEncoder(nn.Module):
    """nn.DataParallel dispatches through forward() only -- encode_image is
    unreachable on a wrapped module, so the encode call has to BE forward()."""

    def __init__(self, m):
        super().__init__()
        self.clip_model = m

    def forward(self, px):
        return self.clip_model.encode_image(px)


def _norm(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def encode_texts(texts, model, tok, device):
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_TEXT), desc="  text "):
            out.append(_norm(model.encode_text(
                tok(texts[i:i + BATCH_TEXT]).to(device)).float()).cpu())
    return torch.cat(out)


def encode_texts_raw_at_layers(texts, model, tok, device, layers, batch_size=BATCH_TEXT):
    """
    Returns {layer_idx: (N, d) tensor} of RAW [EOS] hidden states -- after
    CLIP's own ln_final, but WITHOUT the text_projection head -- at each
    0-indexed transformer layer in `layers`. This is the residual-stream
    space the paper's ECN/Option-D correction heads consume (NOT the
    projected, cosine-comparable space lcd_analysis.py's per-layer
    features live in -- those two are for different purposes and are
    not interchangeable).

    Stops the forward pass after max(layers) rather than running all L
    layers, since callers (e.g. feature caching for a fixed l_p/l_a) only
    ever need a couple of specific layers, not the full LCD curve.
    """
    max_layer = max(layers)
    out = {l: [] for l in layers}
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="  raw-layer feats"):
            tokens = tok(texts[i:i + batch_size]).to(device)
            cast_dtype = model.transformer.get_cast_dtype()
            x = model.token_embedding(tokens).to(cast_dtype)
            x = x + model.positional_embedding.to(cast_dtype)
            attn_mask = model.attn_mask
            eos_idx = tokens.argmax(dim=-1)
            for l, blk in enumerate(model.transformer.resblocks):
                x = blk(x, attn_mask=attn_mask)
                if l in out:
                    h = model.ln_final(x)[torch.arange(x.shape[0], device=device), eos_idx]
                    out[l].append(h.float().cpu())
                if l == max_layer:
                    break
    return {l: torch.cat(v) for l, v in out.items()}


def _wrap(text, tmpl):
    """
    Lowercase the first letter and drop the period when wrapping, so
    'a photo of A man in a kitchen...' never reaches the encoder.
    Acronyms and proper nouns keep their case.
    """
    if tmpl == "{}":
        return text
    t = str(text).strip().rstrip(".")
    if not t:
        return t
    first = t.split()[0]
    acronym = first not in ("A", "An", "I") and (
        first.isupper() or (len(first) > 1 and first[1:].lower() != first[1:]))
    if not acronym:
        t = t[0].lower() + t[1:]
    return tmpl.format(t)


# Nouns ending in 's' that are actually singular / mass nouns -- 'a {noun}'
# IS grammatical for these, unlike a true plural. Not exhaustive; extend as
# new false positives turn up in generated objects (spot-check a sample
# after each generation batch rather than trying to enumerate this fully
# up front).
_FALSE_PLURAL_S = {
    "species", "glasses", "news", "physics", "series", "means", "gas",
    "bus", "class", "grass", "canvas", "campus", "octopus", "virus",
    "corps",
}


def looks_plural(obj):
    """
    Heuristic plural detector for open-vocabulary, LLM-generated object
    phrases -- these won't reliably follow a 'always singular' instruction
    at 80K-generation scale, so the encoding side has to be robust to
    whatever comes out, not just the prompt. Checks the LAST word of a
    multi-word phrase (e.g. 'vending machines' -> check 'machines'),
    since that's the noun that governs agreement with the article.
    """
    last = re.findall(r"[a-z]+", obj.lower())
    if not last:
        return False
    w = last[-1]
    if w in _FALSE_PLURAL_S or w in PLURAL_ONLY:
        return w in PLURAL_ONLY  # PLURAL_ONLY entries ARE plural by definition
    return w.endswith("s") and not w.endswith("ss") and len(w) > 3


def _b_text(tmpl, obj):
    """'a photo of a skis' / 'a photo of a vending machines' is
    ungrammatical -- drop the article for plurals (both the fixed COCO
    whitelist and heuristically-detected plurals from open-vocab
    generation), and fix a/an before a vowel."""
    if obj in PLURAL_ONLY or looks_plural(obj):
        return re.sub(r"\b(a|an|the|one) \{\}", "{}", tmpl).format(obj)
    if obj[0].lower() in "aeiou":
        tmpl = re.sub(r"\ba \{\}", "an {}", tmpl)
    return tmpl.format(obj)


def encode_ensemble(texts, model, tok, device, templates):
    """Mean of L2-normalised embeddings across templates, renormalised."""
    acc = None
    for tmpl in templates:
        v = encode_texts([_wrap(t, tmpl) for t in texts], model, tok, device)
        acc = v if acc is None else acc + v
    return _norm(acc / len(templates))


def encode_images(paths, enc, prep, device, bs):
    """
    Row i always corresponds to paths[i]. A failed load emits a zero row
    rather than being dropped -- dropping shifts every downstream index and
    silently corrupts R@k.
    """
    chunks, failed, dim = [], [], None
    with torch.no_grad():
        for i in tqdm(range(0, len(paths), bs), desc="  image"):
            batch = paths[i:i + bs]
            ts, ok = [], []
            for j, p in enumerate(batch):
                try:
                    ts.append(prep(Image.open(p).convert("RGB")))
                    ok.append(j)
                except Exception as e:
                    print(f"    [WARN] {p}: {e}")
                    failed.append(i + j)
            if ts:
                emb = _norm(enc(torch.stack(ts).to(device)).float()).cpu()
                dim = emb.shape[1]
            out = torch.zeros(len(batch), dim or 1)
            for k, j in enumerate(ok):
                out[j] = emb[k]
            chunks.append(out)
    if dim is None:
        raise RuntimeError("No images encoded -- check --image-root")
    chunks = [c if c.shape[1] == dim else torch.zeros(c.shape[0], dim)
              for c in chunks]
    res = torch.cat(chunks)
    assert res.shape[0] == len(paths)
    if failed:
        print(f"  [WARN] {len(failed)} images zero-filled")
    return res


def resolve(rel, root):
    base = os.path.basename(rel)
    for c in (rel, os.path.join(root, rel), os.path.join(root, base),
              os.path.join(root, "val2017", base)):
        if os.path.isfile(c):
            return c
    return os.path.join(root, base)


# ---------------------------------------------------------------------------
# Repulsion + ranking
# ---------------------------------------------------------------------------

def repel(eA, eB, phi_deg, has_b, eps=1e-6):
    """
    Rotate eA away from eB by phi inside span(eA, eB).

    Rows without a b-vector, and rows where eA is (anti)parallel to eB so the
    plane is undefined, pass through unchanged rather than being corrupted.
    """
    c = (eA * eB).sum(-1, keepdim=True)
    perp = eB - c * eA
    n = perp.norm(dim=-1, keepdim=True)
    ok = has_b.unsqueeze(-1) & (n > eps)
    u = torch.where(ok, perp / n.clamp_min(eps), torch.zeros_like(perp))
    p = torch.deg2rad(torch.tensor(float(phi_deg)))
    out = torch.cos(p) * eA - torch.sin(p) * u
    return torch.where(ok, _norm(out), eA), (~ok).squeeze(-1).sum().item()


def project_away(eA, eB, has_b, eps=1e-6):
    """
    Parameter-free replacement for repel() (see chat): rejects eA onto the
    orthogonal complement of eB -- removes exactly the component of the
    affirmed embedding eA that lies ALONG the negated-object embedding eB,
    then renormalizes:

        a_perp_B = norm(eA - (eA . eB) * eB)

    This is a different decomposition than repel()'s rotation: repel()
    projects eB onto eA's orthogonal complement and rotates eA a FIXED
    angle phi_deg toward the opposite of that direction (a tunable,
    angle-parameterized move). This function instead projects eA itself
    onto eB's orthogonal complement directly -- no angle, nothing to
    sweep, and (unlike repel) it's idempotent: re-applying it to its own
    output is a no-op, since the result is already orthogonal to eB.

    Rows without a b-vector, or where eA/eB are (anti)parallel (the
    orthogonal complement is undefined), pass through unchanged --
    identical fallback convention to repel().

    Returns (projected_embeddings, n_passthrough_rows) -- same return
    shape as repel()/repel_adaptive() for drop-in use at their call sites.
    """
    c = (eA * eB).sum(-1, keepdim=True)
    perp = eA - c * eB
    n = perp.norm(dim=-1, keepdim=True)
    ok = has_b.unsqueeze(-1) & (n > eps)
    out = torch.where(ok, perp / n.clamp_min(eps), eA)
    return out, (~ok).squeeze(-1).sum().item()


def repel_adaptive(eA, eB, phi_deg, has_b, eps=1e-6):
    """
    Same geometry as repel(), but phi_deg is a PER-ROW tensor of shape
    (N,) instead of one global scalar -- lets the rotation angle vary
    per caption (e.g. scaled by a per-caption divergence signal)
    rather than applying one fixed angle to every row uniformly.

    Rows without a b-vector, or where eA/eB are (anti)parallel, pass
    through unchanged -- identical fallback behavior to repel().
    """
    c = (eA * eB).sum(-1, keepdim=True)
    perp = eB - c * eA
    n = perp.norm(dim=-1, keepdim=True)
    ok = has_b.unsqueeze(-1) & (n > eps)
    u = torch.where(ok, perp / n.clamp_min(eps), torch.zeros_like(perp))
    p = torch.deg2rad(phi_deg).unsqueeze(-1)  # (N, 1)
    out = torch.cos(p) * eA - torch.sin(p) * u
    return torch.where(ok, _norm(out), eA), (~ok).squeeze(-1).sum().item()


def encode_final_and_peak(texts, model, tok, device, peak_layer, batch_size=BATCH_TEXT):
    """
    Returns (f_T, f_peak), both (N, d) L2-normalized and PROJECTED into
    the same comparable embedding space (ln_final + text_projection),
    matching lcd_analysis.py's per-layer projection methodology.

    Distinct from encode_texts_raw_at_layers, which deliberately
    returns UNprojected features for the ECN's residual-stream input --
    those two spaces are not comparable via cosine similarity and these
    two functions are not interchangeable. Here, both f_T and f_peak
    need to live in the same space specifically so cos(f_T, f_peak) is
    a meaningful divergence signal.
    """
    f_T_out, f_peak_out = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="  final+peak"):
            batch = texts[i:i + batch_size]
            tokens = tok(batch).to(device)
            B = tokens.shape[0]
            eos_idx = tokens.argmax(dim=-1)
            cast_dtype = model.transformer.get_cast_dtype()
            x = model.token_embedding(tokens).to(cast_dtype)
            x = x + model.positional_embedding.to(cast_dtype)
            attn_mask = model.attn_mask

            f_peak = None
            for l, blk in enumerate(model.transformer.resblocks):
                x = blk(x, attn_mask=attn_mask)
                if l == peak_layer:
                    peak_eos = model.ln_final(x)[torch.arange(B, device=device), eos_idx]
                    f_peak = _norm(peak_eos.float() @ model.text_projection.float())
            # loop runs to the LAST layer regardless (no early stop --
            # unlike the ECN extractor, we need the final layer too)
            f_T = model.ln_final(x)[torch.arange(B, device=device), eos_idx]
            f_T = _norm(f_T.float() @ model.text_projection.float())

            f_T_out.append(f_T.cpu())
            f_peak_out.append(f_peak.cpu())
    return torch.cat(f_T_out), torch.cat(f_peak_out)


def ranks_of(q, g, targets, chunk=2048):
    gt = g.float().t().contiguous()
    t = torch.as_tensor(targets, dtype=torch.long)
    out = []
    for s in range(0, q.shape[0], chunk):
        sims = q[s:s + chunk].float() @ gt
        out.append((sims > sims.gather(1, t[s:s + chunk].unsqueeze(1))).sum(1) + 1)
    return torch.cat(out)


def load_negclip(arch, checkpoint_path, device):
    """
    Load a locally-checkpointed NegCLIP into an open_clip model of the given
    architecture. Handles the common wrapper keys (state_dict/model/
    model_state_dict) and a DataParallel "module." prefix. Reports missing/
    unexpected keys so a wrong --arch shows up immediately rather than as a
    silently-broken model.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=None)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
    if not isinstance(state, dict):
        raise SystemExit(f"Could not find a state_dict inside {checkpoint_path}. "
                         f"Top-level keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")

    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    n_model = len(model.state_dict())
    print(f"  loaded {checkpoint_path}")
    print(f"  arch={arch}  model params: {n_model}  "
          f"missing: {len(missing)}  unexpected: {len(unexpected)}")
    if missing:
        print(f"    missing e.g.    : {missing[:5]}")
    if unexpected:
        print(f"    unexpected e.g. : {unexpected[:5]}")
    if len(missing) > 0.1 * n_model or len(unexpected) > 0.1 * n_model:
        print("  " + "!" * 60)
        print("  !! >10% of keys did not match. Likely wrong --arch, or this")
        print("  !! checkpoint is not a plain open_clip state_dict. Check")
        print("  !! before trusting any numbers below.")
        print("  " + "!" * 60)

    model.eval().to(device)
    return model, preprocess


def checkpoint_fp(path):
    """Fast, collision-resistant-enough identity for cache namespacing: path,
    size, mtime. Avoids hashing the full (often ~600MB) file on every run."""
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}"
                        .encode()).hexdigest()[:12]