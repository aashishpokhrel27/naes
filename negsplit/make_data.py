"""
NegSplit training data -- built from CC3M captions and our own semantics only.

No COCO captions, and nothing taken from VALSE or NegRefCOCOg (no benchmark phrases, images, or labels).
Every row is (text, route, negated span, denied-scope span) with labels known BY CONSTRUCTION.

Semantics (ours):
    negated   the negation cue AND its scope, to the end of the clause      "without a shirt look back"
    neg_obj   the scope after the cue (what is denied)                      "a shirt look back"
    affirmed  the text with the negated span cut out                        "a boy"
    counterfactual   affirmed + the negated span with its negation flipped  "a boy with a shirt look back"
    predicate  True when content survives in the affirmed part (positive or hybrid), False for bare negation
    route      positive (no negation) | hybrid (negation + a predicate survives) | bare (nothing affirmed left)

Sources
    CC3M    every caption used as an affirmed part or a positive comes from the CC3M pool
            (data_pipeline_v2/data/pool/cc_pool.csv, the same pool as the existing hybrid data)
    hybrid  the existing data_pipeline_v2 hybrids (CC3M caption + one of 55 clause templates)
    sem     our four semantic classes, each with several cues, a CC3M caption OR a short synthetic anchor as the
            affirmed part:  existence ("without a shirt looking back", ", but no dog"), event ("not wearing a hat",
            "who does not hold a cup"), attribute/state ("that is not red", "not fully visible"),
            relation ("not on the table", "that is not next to a dog")
    bare    existence negations with nothing affirmed left ("A dog is not present in this image", "There is no dog
            in the scene", "This scene is dog-free", "no dog")
    positive  CC3M captions, framed CC3M captions, and the AFFIRMATIVE twin of each semantic pattern
            ("a boy with a shirt looking back", "the vase that is red") so that cue words, not scaffolding, decide

Some (family, cue) patterns are held out of training and written to dev_heldout.csv.

  python make_data.py --out-dir data --preview 4     # print samples only
  python make_data.py --out-dir data
"""
import argparse
import random
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "decomposer"))
sys.path.append(str(ROOT / "data_pipeline_v2"))      # appended: its postprocess.py must not shadow decomposer/postprocess.py
from negsplit import affirmed_raw, compose_counterfactual  # noqa: E402
from postprocess import to_a_text  # noqa: E402

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]
EXTRA = ["tree", "flower", "window", "door", "table", "sofa", "lamp", "mirror", "painting", "pen", "pencil", "paper",
         "computer", "phone", "camera", "guitar", "piano", "drum", "hat", "shirt", "jacket", "shoe", "watch", "ring",
         "necklace", "bag", "basket", "box", "bucket", "glass", "plate", "mug", "pot", "pan", "candle", "curtain",
         "pillow", "blanket", "rug", "shelf", "fence", "gate", "bridge", "building", "house", "tower", "road",
         "street", "sign", "flag", "balloon", "kitten", "puppy", "rabbit", "duck", "goose", "fish", "butterfly",
         "monkey", "lion", "tiger", "deer", "pig", "goat", "chicken", "helmet", "scarf", "glove", "sock", "boot",
         "coat", "dress", "skirt", "sunglasses", "beard", "mustache", "wheel", "engine", "sail", "paddle", "ladder",
         "rope", "chain", "lock", "key", "coin", "ticket", "map", "menu", "napkin", "tray", "cheese", "bread",
         "egg", "soup", "salad", "cookie", "candy", "coffee", "tea", "juice", "beer", "wine", "milk", "sauce",
         "mountain", "hill", "river", "lake", "beach", "cloud", "star", "moon", "sun", "rainbow", "statue",
         "fountain", "tent", "microphone", "speaker", "screen", "printer", "lightbulb"]
OBJECTS = COCO80 + [o for o in EXTRA if o not in COCO80]
MASS = {"water", "grass", "snow", "sand", "smoke", "fire", "coffee", "tea", "juice", "beer", "wine", "milk",
        "cheese", "bread", "sauce", "soup", "salad", "candy"}
PLURAL_ONLY = {"skis", "scissors", "sunglasses", "glasses"}
PEOPLE = ["man", "woman", "boy", "girl", "person", "child", "lady", "player", "guy", "kid", "worker", "rider"]
ANIMALS = ["dog", "cat", "horse", "cow", "sheep", "giraffe", "elephant", "zebra", "bear", "bird", "goat", "pig"]
THINGS = ["bench", "chair", "vase", "bus", "car", "train", "truck", "boat", "bed", "couch", "clock", "bottle",
          "cup", "bowl", "plate", "pizza", "cake", "sandwich", "umbrella", "motorcycle", "bicycle", "sign", "door",
          "window", "lamp", "box", "basket", "flag"]
# (base form, gerund form): activities written by us
ACTIVITIES = [("look back", "looking back"), ("stand still", "standing still"), ("sit down", "sitting down"),
              ("walk away", "walking away"), ("face the camera", "facing the camera"), ("smile", "smiling"),
              ("hold a cup", "holding a cup"), ("wear a hat", "wearing a hat"), ("carry a bag", "carrying a bag"),
              ("eat a sandwich", "eating a sandwich"), ("ride a bike", "riding a bike"), ("read a book", "reading a book"),
              ("look at the sky", "looking at the sky"), ("lean on a wall", "leaning on a wall"),
              ("play with a ball", "playing with a ball"), ("drink water", "drinking water"),
              ("wave a flag", "waving a flag"), ("push a cart", "pushing a cart"), ("open a door", "opening a door"),
              ("wear a coat", "wearing a coat"), ("hold an umbrella", "holding an umbrella"), ("run", "running"),
              # added after the neg_type transfer check (see chat): these gerunds/participles were confused with
              # "attribute" on NegRefCOCOg's real text because no event: pattern had ever used them
              ("touch a person", "touching a person"), ("use a bed", "using a bed"), ("graze", "grazing"),
              ("swing a racket", "swinging a racket"), ("try to eat something", "trying to eat something"),
              ("kick a ball", "kicking a ball"), ("pull a cart", "pulling a cart")]
STATES = ["red", "blue", "green", "white", "black", "brown", "yellow", "pink", "gray", "fully visible", "in focus",
          "open", "closed", "clean", "empty", "full", "turned on", "broken", "wet", "dry", "large", "small",
          "partly hidden", "upside down", "lit", "folded"]
PARTS = ["handle", "lid", "door", "wheel", "tail", "face", "hand", "leg", "label", "cover", "top", "base"]
SUBJ_STATES = ["visible", "fully visible", "showing", "open", "closed", "attached", "clean", "in view"]
PREPS = ["on", "next to", "near", "in front of", "behind", "under", "beside", "inside", "above", "across from"]
CTX = ["this image", "the image", "this picture", "the picture", "this photo", "the photo", "this scene",
       "the scene", "the frame", "this shot", "the photograph", "the room", "the background"]
STATES_NEG = ["present", "visible", "shown", "included", "depicted", "featured", "seen", "captured", "found"]
STATES_POS = ["present", "visible", "shown", "included", "depicted", "featured", "seen", "captured"]
VERBS_SHOW = ["shows", "features", "contains", "includes", "depicts", "presents", "displays", "captures", "has"]
VERBS_NOT = ["contain", "include", "feature", "show", "depict", "display", "have", "capture"]
NEGATORS = {"no", "not", "none", "nobody", "nothing", "never", "without", "nowhere", "neither", "nor", "lack",
            "lacks", "lacked", "lacking", "absent", "absence", "devoid", "empty", "missing", "misses", "noone",
            "minus", "sans", "cannot", "isn't", "aren't", "wasn't", "weren't", "doesn't", "don't", "didn't",
            "hasn't", "haven't", "can't", "won't"}
TRAIL_CONN = re.compile(r"[\s,;:]+(?:as|though|however|while|whereas|but|and|so|yet|where|when|although|with)?[\s,;:]*$", re.I)
NEG_TOKEN_RE = re.compile(r"\b(not|no|never|nowhere|nobody|absent|missing|without)\b|n't\b", re.I)

# (family:cue) patterns held out of training, measured separately in dev_heldout.csv
HELD_OUT = {"exist:and no", "event:who does not", "attr:, but not", "rel:across from", "bare:lacks_devoid", "bare:not_single"}


# ------------------------------------------------------------------ helpers
def cap1(s):
    return s[:1].upper() + s[1:]


def plural(w):
    irregular = {"person": "people", "man": "men", "woman": "women", "child": "children", "sheep": "sheep",
                 "fish": "fish", "mouse": "mice", "knife": "knives", "tv": "tvs", "glass": "glasses"}
    ws = w.split()
    last = ws[-1]
    if last in irregular:
        p = irregular[last]
    elif last.endswith(("s", "x", "ch", "sh")):
        p = last + "es"
    elif last.endswith("y") and last[-2:-1] not in "aeiou":
        p = last[:-1] + "ies"
    else:
        p = last + "s"
    return " ".join(ws[:-1] + [p])


def is_plural(ph):
    ws = ph.lower().split()
    if ws[0] in ("a", "an", "the", "any", "some") or ph in MASS:
        return False
    return ws[-1] in PLURAL_ONLY or (ws[-1].endswith("s") and not ws[-1].endswith(("ss", "us")))


def be(ph):
    return "are" if is_plural(ph) else "is"


def art_obj(o):
    return o if (o in MASS or o in PLURAL_ONLY) else f"{'an' if o[0] in 'aeiou' else 'a'} {o}"


def phrase(rng, allow_any=False, pool=None):
    """(noun phrase with determiner, bare noun form): 'a dog' / 'dogs' / 'water' / 'any dog'."""
    obj = rng.choice(pool or OBJECTS)
    if obj in MASS or obj in PLURAL_ONLY:
        return obj, obj
    r = rng.random()
    if r < 0.2:
        p = plural(obj)
        return p, p
    if allow_any and r < 0.3:
        return f"any {obj}", obj
    return art_obj(obj), obj


def noun_form(rng):
    obj = rng.choice(OBJECTS)
    if obj in MASS or obj in PLURAL_ONLY:
        return obj
    return plural(obj) if rng.random() < 0.4 else obj


def build(parts):
    """parts: [(text, role)], role in aff | neg | obj (obj is inside the negated span). Returns text, negated span, scope span."""
    text, lo, hi, ob = "", None, None, None
    for t, role in parts:
        s = len(text)
        text += t
        e = len(text)
        if role in ("neg", "obj"):
            lo = s if lo is None else lo
            hi = e
        if role == "obj":
            ob = (s, e) if ob is None else (ob[0], e)
    return text, (lo, hi) if lo is not None else None, ob


POS_TAILS = ["in the corner", "on the left", "on the right", "in the middle", "near the window", "next to the door",
             "at the front", "in the background", "by the wall"]


def synth_anchor(rng):
    """Short affirmed noun phrases: with a determiner (65%) or a bare noun / adjective + noun (35%); sometimes a positional tail."""
    noun = rng.choice(PEOPLE + ANIMALS + THINGS)
    if rng.random() < 0.35:
        adj = rng.choice(["", "", "", "red ", "blue ", "green ", "white ", "black ", "small ", "large ", "old ", "wooden ", "striped "])
        a = f"{adj}{noun}"
    else:
        det = rng.choice(["the", "a", "a", "the"])
        adj = rng.choice(["", "", "", "little ", "young ", "brown ", "white ", "large ", "old ", "tall ", "small "])
        a = f"{det} {adj}{noun}"
    if rng.random() < 0.25:
        a += " " + rng.choice(POS_TAILS)
    return a


def cue_parts(anchor, cue, scope, rng, period=True):
    """affirmed part + cue + scope (+ optional final period). Leading whitespace of the cue stays with the affirmed part."""
    lead = cue[:len(cue) - len(cue.lstrip())]
    end = "." if (period and rng.random() < 0.7) else ""
    return [(anchor + lead, "aff"), (cue.lstrip(), "neg"), (scope, "obj"), (end, "neg")]


class Anchors:
    """Affirmed parts: a CC3M caption or a short synthetic phrase."""

    def __init__(self, cc, rng):
        self.cc, self.rng = cc, rng

    def get(self):
        if self.cc and self.rng.random() < 0.5:
            return self.rng.choice(self.cc).strip().rstrip(".").rstrip(",")
        return synth_anchor(self.rng)


def activity(r, base=False):
    b, g = r.choice(ACTIVITIES)
    return b if base else g


# ------------------------------------------------- semantic hybrids (route hybrid)
def semantic_patterns():
    """{pattern name: fn(rng, anchor) -> parts}. Trailing scope: the negated span runs from the cue to the end of the clause."""
    P = {}

    def exist(cue, det_scope):
        def fn(r, anchor):
            ph = phrase(r, allow_any=(cue.strip() in ("without", "lacking")))[0] if det_scope else noun_form(r)
            scope = ph + (" " + activity(r, base=r.random() < 0.4) if r.random() < 0.35 else "")
            c = f", but there {be(ph)} no " if cue.strip() == ", but there is no" else cue
            return cue_parts(anchor, c, scope, r)
        return fn

    def has_not(cue):
        def fn(r, anchor):
            ph, _ = phrase(r)
            scope = ph + r.choice(["", "", " on it", " in it"])
            return cue_parts(anchor, cue, scope, r)
        return fn

    for cue in [" that does not have ", " which does not have ", " who does not have ", " that has no ", " that doesn't have ",
                " not including ", ", not including "]:   # "not including X" reads as an existence exclusion, like "does not have X"
        P[f"exist:{cue.strip()}"] = exist(cue, False) if cue.strip().endswith(" no") else has_not(cue)

    for cue, det in [(" without ", True), (" lacking ", True), (", minus ", True), (", sans ", True),
                     (" with no ", False), (", with no ", False), (", but no ", False), (", but there is no ", False),
                     (", and no ", False), (" and no ", False)]:
        P[f"exist:{cue.strip()}"] = exist(cue, det)

    def event(cue, base):
        return lambda r, anchor: cue_parts(anchor, cue, activity(r, base=base), r)

    for cue, base in [(" not ", False), (" that is not ", False), (" who is not ", False), (" which is not ", False),
                      (", but not ", False), (" who does not ", True), (", but does not ", True)]:
        P[f"event:{cue.strip()}"] = event(cue, base)

    def attr(cue):
        return lambda r, anchor: cue_parts(anchor, cue, r.choice(STATES), r)

    for cue in [" that is not ", " which is not ", " not ", ", but not ", " and not "]:
        P[f"attr:{cue.strip()}"] = attr(cue)

    def rel(cue):
        def fn(r, anchor):
            return cue_parts(anchor, cue, f"{r.choice(PREPS[:-1])} {r.choice(['the', 'a'])} {r.choice(THINGS + ANIMALS + PEOPLE)}", r)
        return fn

    for cue in [" not ", " that is not ", " which is not ", ", but not "]:
        P[f"rel:{cue.strip()}"] = rel(cue)

    # a relative clause with its own subject: "... whose handle is not visible", "... that the lid is not closed"
    def subj_whose(r, anchor):
        part = r.choice(PARTS)
        return [(anchor + " ", "aff"), ("whose ", "neg"), (part, "obj"), (f" is not {r.choice(SUBJ_STATES)}", "neg"),
                (r.choice([".", ""]), "neg")]

    def subj_that(r, anchor):
        part = r.choice(PARTS)
        return [(anchor + " ", "aff"), ("that ", "neg"), (f"the {part}", "obj"), (f" is not {r.choice(SUBJ_STATES)}", "neg"),
                (r.choice([".", ""]), "neg")]
    P["subj:whose"] = subj_whose
    P["subj:that"] = subj_that
    P["rel:across from"] = lambda r, anchor: cue_parts(
        anchor, " not ", f"across from {r.choice(['the', 'a'])} {r.choice(THINGS)}", r)
    return P


def affirmative_twins():
    """The same scaffolding with an AFFIRMATIVE cue: the route must depend on the cue, not on the scope wording."""
    def w(r, anchor):
        ph, _ = phrase(r)
        return [(anchor + " with " + ph + (" " + activity(r) if r.random() < 0.35 else "") + ".", "aff")]

    def ev(r, anchor):
        return [(f"{anchor} {r.choice(['', 'that is ', 'who is ', 'which is '])}{activity(r)}.", "aff")]

    def at(r, anchor):
        return [(f"{anchor} {r.choice(['that is ', 'which is ', ''])}{r.choice(STATES)}.", "aff")]

    def rl(r, anchor):
        return [(f"{anchor} {r.choice(['', 'that is ', 'which is '])}{r.choice(PREPS)} "
                 f"{r.choice(['the', 'a'])} {r.choice(THINGS + ANIMALS)}.", "aff")]

    def both(r, anchor):
        ph, _ = phrase(r)
        return [(f"{anchor} and {ph}.", "aff")]

    return {"pos:with": w, "pos:event": ev, "pos:attr": at, "pos:rel": rl, "pos:and": both}


# ---------------------------------------------------------- bare negation patterns
def bare_patterns():
    def b_not_state(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(cap1(ph), "obj"), (f" {be(ph)} not {r.choice(STATES_NEG)} in {c}.", "neg")]

    def b_absent(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(cap1(ph), "obj"), (f" {be(ph)} absent from {c}.", "neg")]

    def b_nowhere(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(cap1(ph), "obj"), (f" {be(ph)} nowhere to be {r.choice(['seen', 'found'])} in {c}.", "neg")]

    def b_missing(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(cap1(ph), "obj"), (f" {be(ph)} missing from {c}.", "neg")]

    def b_no_state(r):
        n = noun_form(r); c = r.choice(CTX)
        return [("No ", "neg"), (n, "obj"), (f" {be(n)} {r.choice(STATES_POS)} in {c}.", "neg")]

    def b_there_no(r):
        n = noun_form(r); c = r.choice(CTX)
        return [(f"There {be(n)} no ", "neg"), (n + f" in {c}", "obj"), (".", "neg")]

    def b_does_not(r):
        ph, _ = phrase(r, allow_any=True); c = cap1(r.choice(CTX))
        return [(f"{c} does not {r.choice(VERBS_NOT)} ", "neg"), (ph, "obj"), (".", "neg")]

    def b_has_no(r):
        n = noun_form(r); c = cap1(r.choice(CTX))
        return [(f"{c} {r.choice(['has', 'shows', 'contains', 'features'])} no ", "neg"), (n, "obj"), (".", "neg")]

    def b_lacks_devoid(r):
        ph, _ = phrase(r); c = cap1(r.choice(CTX))
        return [(f"{c} {r.choice(['lacks', 'is devoid of', 'is empty of', 'is void of'])} ", "neg"), (ph, "obj"), (".", "neg")]

    def b_free(r):
        n = r.choice(OBJECTS); c = cap1(r.choice(CTX))
        if r.random() < 0.5:
            return [(f"{c} is ", "neg"), (n, "obj"), ("-free.", "neg")]
        return [("This is a ", "neg"), (n, "obj"), ("-free scene.", "neg")]

    def b_not_single(r):
        n = r.choice([o for o in OBJECTS if o not in MASS and o not in PLURAL_ONLY]); c = r.choice(CTX)
        return [("Not ", "neg"), (f"a single {n}", "obj"), (f" is {r.choice(STATES_POS)} in {c}.", "neg")]

    def b_short_state(r):
        ph, _ = phrase(r)
        return [(cap1(ph), "obj"), (f" {be(ph)} not {r.choice(STATES_NEG)}.", "neg")]

    def b_fragment(r):
        n = noun_form(r)
        k = r.random()
        if k < 0.4:
            return [("no ", "neg"), (n, "obj")]
        if k < 0.7:
            ph, _ = phrase(r)
            return [("without ", "neg"), (ph, "obj")]
        return [(n, "obj"), (r.choice([" not present", " not visible", " absent", " missing"]), "neg")]

    return {"bare:not_state": b_not_state, "bare:absent": b_absent, "bare:nowhere": b_nowhere,
            "bare:missing": b_missing, "bare:no_state": b_no_state, "bare:there_no": b_there_no,
            "bare:does_not": b_does_not, "bare:has_no": b_has_no, "bare:lacks_devoid": b_lacks_devoid,
            "bare:free": b_free, "bare:not_single": b_not_single, "bare:short_state": b_short_state,
            "bare:fragment": b_fragment}


def positive_scaffold_patterns():
    def p_state(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(f"{cap1(ph)} {be(ph)} {r.choice(STATES_POS)} in {c}.", "aff")]

    def p_there(r):
        ph, _ = phrase(r); c = r.choice(CTX)
        return [(f"There {be(ph)} {ph} in {c}.", "aff")]

    def p_shows(r):
        ph, _ = phrase(r); c = cap1(r.choice(CTX))
        return [(f"{c} {r.choice(VERBS_SHOW)} {ph}.", "aff")]

    def p_two(r):
        a, _ = phrase(r); b, _ = phrase(r); c = cap1(r.choice(CTX))
        return [(f"{c} {r.choice(VERBS_SHOW)} {a} and {b}.", "aff")]

    def p_trap(r):
        n = r.choice(THINGS)
        return [(r.choice([f"This image shows a free-standing {n}.", f"The {n} is large and clean.",
                            f"A {n} is clearly visible in this image."]), "aff")]

    return {"pos:state": p_state, "pos:there": p_there, "pos:shows": p_shows, "pos:two": p_two, "pos:trap": p_trap}


# 4-way negation type (existence/attribute/action/relation), for an auxiliary head that could let the
# counterfactual be worded per-type instead of by one fixed rewrite rule (see chat) -- derived for free from
# the pattern name every row already carries, not from any new generation logic or annotation.
FAMILY_TO_TYPE = {"exist": "existence", "bare": "existence", "template": "existence",
                  "attr": "attribute",
                  "subj": "part_state",   # subj:whose/that: a PART's state ("whose handle is not showing") -- kept
                                          # distinct from plain attribute (see chat): compose_counterfactual's
                                          # adjective-fronting template needs neg_obj to be a state word, but
                                          # here it's a part name, so firing that template on these breaks the
                                          # phrase ("a leg umbrella"). The existing generic rewrite already
                                          # handles them fine ("whose handle is showing"), so part_state gets no
                                          # special template -- this label only keeps the classifier from
                                          # conflating the two, so the fronting template doesn't misfire on them.
                  "event": "action", "rel": "relation"}


def neg_type_of(pattern):
    fam = str(pattern).split(":")[0].split("_")[0]
    return FAMILY_TO_TYPE.get(fam, "none")                            # positive rows (pos:*, cc3m_caption, framed_cc3m) -> none


# ---------------------------------------------------------------------- rows
def finish(rec):
    t = rec["text"]
    rec["predicate"] = rec["route"] != "bare"
    rec["neg_type"] = neg_type_of(rec["pattern"])
    rec["neg_obj"] = t[rec["obj_s"]:rec["obj_e"]].strip(" ,.;:").lower() if rec["obj_s"] >= 0 else ""
    if rec["route"] == "hybrid":
        rec["affirmed"] = to_a_text(t, rec["neg_s"], rec["neg_e"])
        rec["negated"] = t[rec["neg_s"]:rec["neg_e"]]
        rec["counterfactual"] = (compose_counterfactual(affirmed_raw(t, rec["neg_s"], rec["neg_e"]), rec["negated"],
                                                        rec["neg_type"], rec["neg_obj"])
                                 if rec["neg_s"] > 0 else "")
    elif rec["route"] == "bare":
        rec["affirmed"], rec["negated"], rec["counterfactual"] = "", t, ""
    else:
        rec["affirmed"], rec["negated"], rec["counterfactual"] = t, "", ""
    return rec


def row_from_parts(parts, route, source, pattern):
    text, neg, obj = build(parts)
    if route == "bare":
        neg = (0, len(text))
    if route == "positive":
        neg = obj = None
    return finish({"text": text, "route": route, "source": source, "pattern": pattern,
                   "neg_s": neg[0] if neg else -1, "neg_e": neg[1] if neg else -1,
                   "obj_s": obj[0] if obj else -1, "obj_e": obj[1] if obj else -1})


def cc3m_captions(csv_path, n, rng):
    caps = pd.read_csv(csv_path, usecols=["caption"])["caption"].dropna().astype(str).tolist()
    rng.shuffle(caps)
    out = []
    for c in caps:
        c = c.strip()
        ws = re.findall(r"[a-z']+", c.lower())
        if 4 <= len(ws) <= 22 and not (set(ws) & NEGATORS) and "n't" not in c.lower() and not re.search(r"-free\b", c.lower()):
            out.append(c)
        if len(out) >= n:
            break
    return out


def existing_hybrid_rows(csv_path, limit, seed):
    """CC3M + clause-template hybrids (data_pipeline_v2). The scope is the text from the denied noun phrase
    (determiner included) to the end of the clause; when a negator follows the object ('a microwave is not present')
    or the clause is a prefix, the scope is the noun phrase only."""
    df = pd.read_csv(csv_path)
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
    out = []
    for r in df.itertuples():
        t, s, e = str(r.hybrid_caption), int(r.span_start_char), int(r.span_end_char)
        if s == 0:                                            # prefix clause: the span stops before the connector that follows it
            while True:
                m = TRAIL_CONN.search(t[:e])
                if not m or m.start() <= 0:
                    break
                e = m.start()
        os_ = oe_ = -1
        m = re.search(r"\b((?:a|an|the|any|some)\s+)?" + re.escape(str(r.negated_object).strip()) + r"(?:s|es)?\b",
                      t[s:e], flags=re.I)
        if m:
            os_, np_end = s + m.start(), s + m.end()
            if s == 0 or NEG_TOKEN_RE.search(t[np_end:e]):
                oe_ = np_end
            else:
                oe_ = e
                while oe_ > os_ and t[oe_ - 1] in " .!?,;":
                    oe_ -= 1
        out.append(finish({"text": t, "route": "hybrid", "source": "hybrid", "pattern": f"template_{r.template_id}",
                           "neg_s": s, "neg_e": e, "obj_s": os_, "obj_e": oe_}))
    return out


def framed_rows(caps, n, rng):
    from caption_frames import frame_caption
    return [finish({"text": frame_caption(c, "zzzz", OBJECTS, rng), "route": "positive", "source": "positive",
                    "pattern": "framed_cc3m", "neg_s": -1, "neg_e": -1, "obj_s": -1, "obj_e": -1})
            for c in rng.sample(caps, min(n, len(caps)))]


def plain_rows(caps):
    return [finish({"text": c, "route": "positive", "source": "positive", "pattern": "cc3m_caption",
                    "neg_s": -1, "neg_e": -1, "obj_s": -1, "obj_e": -1}) for c in caps]


def gen(patterns, names, route, source, n, rng, anchors=None):
    out = []
    for i in range(n):
        name = names[i % len(names)]
        parts = patterns[name](rng, anchors.get()) if anchors else patterns[name](rng)
        out.append(row_from_parts(parts, route, source, name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hybrid-train", default=str(ROOT / "data_pipeline_v2/data/splits/train_final_large.csv"))
    ap.add_argument("--hybrid-dev", default=str(ROOT / "data_pipeline_v2/data/splits/dev_final_large.csv"))
    ap.add_argument("--cc3m", default=str(ROOT / "data_pipeline_v2/data/pool/cc_pool.csv"))
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--n-hybrid", type=int, default=60000, help="rows taken from the existing CC3M hybrid set")
    ap.add_argument("--n-positive", type=int, default=45000)
    ap.add_argument("--n-bare", type=int, default=40000)
    ap.add_argument("--n-semantic", type=int, default=60000, help="existence/event/attribute/relation hybrids")
    ap.add_argument("--n-heldout", type=int, default=2500, help="rows per held-out family")
    ap.add_argument("--dev-frac", type=float, default=0.06)
    ap.add_argument("--preview", type=int, default=0, help="print N samples per pattern and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sem, bare, twins, scaf = semantic_patterns(), bare_patterns(), affirmative_twins(), positive_scaffold_patterns()

    if args.preview:
        A = Anchors(cc3m_captions(args.cc3m, 3000, rng), rng)
        for title, pats, route, anch in (("semantic hybrid", sem, "hybrid", A), ("affirmative twin", twins, "positive", A),
                                          ("bare negation", bare, "bare", None), ("positive scaffold", scaf, "positive", None)):
            for name, fn in pats.items():
                print(f"\n[{title}] {name}{'  (HELD OUT)' if name in HELD_OUT else ''}")
                for _ in range(args.preview):
                    r = row_from_parts(fn(rng, anch.get()) if anch else fn(rng), route, title, name)
                    print(f"  {r['text']!r}\n     route={r['route']:8s} type={r['neg_type']:9s} affirmed={r['affirmed']!r} "
                          f"negated={r['negated']!r} neg_obj={r['neg_obj']!r}\n     cf={r['counterfactual']!r}")
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cc = cc3m_captions(args.cc3m, int(args.n_positive * 1.3) + 20000, rng)
    anchors = Anchors(cc[:20000], rng)
    cc_pos = cc[20000:]
    train_rows = existing_hybrid_rows(args.hybrid_train, args.n_hybrid, args.seed)
    dev_rows = existing_hybrid_rows(args.hybrid_dev, int(args.n_hybrid * args.dev_frac), args.seed)

    n_pl = int(args.n_positive * 0.55)
    gen_rows = plain_rows(cc_pos[:n_pl])
    gen_rows += framed_rows(cc_pos[n_pl:], int(args.n_positive * 0.15), rng)
    gen_rows += gen(twins, list(twins), "positive", "positive", int(args.n_positive * 0.2), rng, anchors)
    gen_rows += gen(scaf, list(scaf), "positive", "positive", int(args.n_positive * 0.1), rng)
    gen_rows += gen(bare, [k for k in bare if k not in HELD_OUT], "bare", "bare", args.n_bare, rng)
    gen_rows += gen(sem, [k for k in sem if k not in HELD_OUT], "hybrid", "sem", args.n_semantic, rng, anchors)
    rng.shuffle(gen_rows)
    n_dev = int(len(gen_rows) * args.dev_frac)
    dev_rows += gen_rows[:n_dev]
    train_rows += gen_rows[n_dev:]

    heldout = (gen(bare, [k for k in bare if k in HELD_OUT], "bare", "bare", args.n_heldout, rng)
               + gen(sem, [k for k in sem if k in HELD_OUT], "hybrid", "sem", args.n_heldout, rng, anchors))

    def dedupe(rows, seen=None):
        seen = seen if seen is not None else set()
        keep = []
        for r in rows:
            if r["text"] not in seen:
                seen.add(r["text"]); keep.append(r)
        return keep

    train_rows = dedupe(train_rows)
    seen_train = {r["text"] for r in train_rows}
    dev_rows = [r for r in dedupe(dev_rows) if r["text"] not in seen_train]
    heldout = [r for r in dedupe(heldout) if r["text"] not in seen_train]
    rng.shuffle(train_rows)
    for name, rows in (("train", train_rows), ("dev", dev_rows), ("dev_heldout", heldout)):
        d = pd.DataFrame(rows)
        d.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:12s} {len(d):7d} rows | routes {d.route.value_counts().to_dict()} | with scope label {(d.obj_s >= 0).sum()} "
              f"| with counterfactual {(d.counterfactual != '').sum()} | neg_type {d.neg_type.value_counts().to_dict()}")
    print(f"held-out patterns (never in train): {sorted(HELD_OUT)}")
    print(f"wrote {out}/train.csv dev.csv dev_heldout.csv")


if __name__ == "__main__":
    main()
