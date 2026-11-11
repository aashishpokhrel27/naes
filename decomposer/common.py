"""
Shared span-decoding logic for the decomposer.

train.py, evaluate.py, and infer.py each need to turn a model's
(start_logits, end_logits) into a token span. This was previously copied
three times with minor drift between copies; consolidated here so there is
one implementation to fix when the decode strategy changes.
"""
import numpy as np


def char_span_to_token_span(offsets, start_char, end_char):
    """
    offsets: list of (char_start, char_end) per token, from a fast tokenizer's
             offset_mapping (special tokens have (0, 0)).
    Returns (start_tok, end_tok) inclusive, or None if the span falls outside
    the truncated window.
    """
    start_tok = end_tok = None
    for i, (ts, te) in enumerate(offsets):
        if ts == te == 0:
            continue  # special token
        if start_tok is None and te > start_char:
            start_tok = i
        if ts < end_char:
            end_tok = i
    if start_tok is None or end_tok is None or start_tok > end_tok:
        return None
    return start_tok, end_tok


def decode_span(start_logits, end_logits, max_ans_len=48, topk=20):
    """
    Best (start, end) with end >= start -- standard SQuAD-style decode.

    Independent argmax over start and end can produce an invalid (end <
    start) pair; this searches the top-k candidates on each side for the
    best VALID pair instead.
    """
    s_idx = np.argsort(start_logits)[-topk:]
    e_idx = np.argsort(end_logits)[-topk:]
    best, bi, bj = -np.inf, int(np.argmax(start_logits)), int(np.argmax(start_logits))
    for i in s_idx:
        for j in e_idx:
            if j < i or (j - i + 1) > max_ans_len:
                continue
            sc = start_logits[i] + end_logits[j]
            if sc > best:
                best, bi, bj = sc, int(i), int(j)
    return bi, bj
