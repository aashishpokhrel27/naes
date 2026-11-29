"""NAES routing: correct bare negatives, with optional candidate context.

Inputs are existing NegSplit score views and affirmative object similarities.
The standalone boundary must be calibrated for those same similarities.
Candidate claims are reference evidence only; their scores are never replaced.
"""

import numpy as np


def correct_bare_naes(native_views, candidate_types, affirmed, negated,
                      object_scores, boundary, *, epsilon=1e-6):
    """Return corrected [views, candidates] scores and the chosen route.

    affirmed/negated are sequences of object-key sequences, one per candidate.
    object_scores maps those keys to image/affirmative-object cosine scores.
    A singleton candidate is supported. Unresolved negatives retain native scores.
    Multi-object negatives use the least favorable absence margin, so every
    denied object must have absence support in the standalone branch.
    """
    native = np.asarray(native_views)
    if native.ndim != 2 or not np.issubdtype(native.dtype, np.floating):
        raise ValueError('native_views must be a floating [views, candidates] array')
    count = native.shape[1]
    if not (len(candidate_types) == len(affirmed) == len(negated) == count):
        raise ValueError('candidate metadata must match the score count')
    if not np.isfinite(native).all() or not np.isfinite(boundary):
        raise ValueError('scores and boundary must be finite')
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    bare = np.array([t == 'pure_negative' for t in candidate_types])
    result = native.copy()
    routes = ['unchanged'] * count
    positive = [tuple(dict.fromkeys(a)) if t != 'pure_negative' else ()
                for t, a in zip(candidate_types, affirmed)]
    negative = [tuple(dict.fromkeys(n)) if t != 'positive_only' else ()
                for t, n in zip(candidate_types, negated)]
    concepts = set(k for group in positive + negative for k in group)
    complete = all(k in object_scores and np.isfinite(object_scores[k])
                   for k in concepts)
    pool_target = None
    if count > 1 and len(concepts) > 1 and complete:
        center = np.mean([object_scores[k] for k in concepts])
        claims = []
        for pos, neg in zip(positive, negative):
            terms = [object_scores[k] - center for k in pos]
            terms += [center - object_scores[k] for k in neg]
            claims.append(np.mean(terms) if terms else 0.)
        spread = np.std(claims)
        if spread > epsilon:
            z = (np.asarray(claims) - np.mean(claims)) / spread
            pool_target = native.mean(axis=1, keepdims=True) + np.maximum(
                native.std(axis=1, keepdims=True), epsilon) * z[None, :]
    for j in np.flatnonzero(bare):
        denied = negative[j]
        if not denied or any(k not in object_scores or
                             not np.isfinite(object_scores[k]) for k in denied):
            routes[j] = 'unresolved_native'
        elif pool_target is not None:
            result[:, j] = pool_target[:, j]
            routes[j] = 'candidate_context'
        else:
            result[:, j] = boundary + min(boundary - object_scores[k]
                                          for k in denied)
            routes[j] = 'standalone_reflection'
    assert np.array_equal(result[:, ~bare], native[:, ~bare])
    return result, routes
