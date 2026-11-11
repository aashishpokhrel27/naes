"""
Post-processing for predicted negation spans.

Import from both template_clipping.py (evaluation) and the inference script
that produces a_text for COCO.csv, so the two use identical logic.

Why this exists: the model's spans are always a SUBSET of the gold span
(precision 1.0), so it never eats positive content -- it only clips the
clause's leading tokens on constructions it hasn't seen:

    gold: 'There is no bed in the image; '   pred: ' no bed in the image;'
    gold: " - there's no keyboard around."   pred: "'s no keyboard around."

snap_to_words widens a span that starts or ends mid-word; strip_glue removes
whatever connective survives. Together they recover the gold a_text on both
of the above, even though span exact-match scores 0.
"""
import re

WORDCH = re.compile(r"[A-Za-z0-9']")

GLUE = {"and", "but", "while", "with", "however", "instead", "rather",
        "though", "although", "yet", "meanwhile", "whereas", "there",
        "is", "are", "was", "which", "where", "who", "that", "showing",
        "shows", "featuring", "features", "depicting", "depicts",
        "captures", "capturing",
        # Discourse adverbs the hybrid-generation LLM uses to lead into
        # the negation clause (e.g. "...pans, and noticeably, there is no
        # fork."). Without these, removing the clause after the adverb
        # leaves a dangling "and noticeably." fragment -- confirmed on
        # 347/25014 (1.39%) rows of a real a_text batch, all sharing this
        # exact pattern.
        "noticeably", "notably", "surprisingly", "interestingly",
        "importantly", "curiously", "strangely", "oddly", "remarkably"}


def snap_to_words(text, s, e):
    """Expand [s, e) outward so it never splits a word."""
    while s > 0 and WORDCH.match(text[s - 1]) and WORDCH.match(text[s]):
        s -= 1
    while e < len(text) and WORDCH.match(text[e]) and WORDCH.match(text[e - 1]):
        e += 1
    return s, e


def strip_glue(s):
    """Remove connectives and punctuation orphaned by the excision.

    The loop re-applies both the leading and trailing GLUE regex on every
    pass until the string stops changing, so a chain like ", and
    noticeably" strips in two passes: "noticeably" first (now the new
    trailing token), then "and" (now trailing after the comma is stripped).
    Adding a new GLUE word therefore composes correctly with existing
    multi-word dangling sequences without any other code change.
    """
    prev = None
    while s != prev:
        prev = s
        s = s.strip(" ,;:.-\u2014")
        s = re.sub(r"^(?:%s)\b\s*" % "|".join(GLUE), "", s, flags=re.I)
        s = re.sub(r"\s*\b(?:%s)$" % "|".join(GLUE), "", s, flags=re.I)
        s = re.sub(r"\s{2,}", " ", s)
        s = re.sub(r"\s+([,;.])", r"\1", s)
        s = re.sub(r"[,;]\s*([,;])", r"\1", s)
    return s.strip()


def to_a_text(text, s, e):
    """Excise [s, e) from text and clean up. This is the positive caption."""
    s, e = snap_to_words(text, s, e)
    out = strip_glue(text[:s] + text[e:])
    return (out[0].upper() + out[1:] + ".") if out else ""