"""Cached, detector-free conditional soft-claim correction for MCQ/retrieval.

S = affirmative/caption anchor + lambda * mean soft signed claim support.
Reference scores come from the full image pool or its 64 images most similar
to the explicitly affirmed object prototypes. Only lambda uses answer labels.
"""
import ast
import csv
import itertools
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
ISSUE = ROOT / 'cache'
OUT = ISSUE / 'outputs/contextual_step1'
LAMBDAS = [0., .25, .5, 1., 2., 4., 8.]
ALIASES = {'motorbike': 'motorcycle', 'aeroplane': 'airplane',
           'sofa': 'couch', 'tvmonitor': 'tv', 'television': 'tv',
           'people': 'person', 'table': 'dining table', 'plant': 'potted plant', 'phone': 'cell phone'}
source = ast.parse((ROOT / 'coco_detector_correction/mcq_held_out_minimal.py').read_text())
NAMES = next(ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'COCO_INSTANCE_CATEGORY_NAMES' for t in n.targets))
NAMES = [n for n in NAMES if n not in ('__background__', 'N/A')]
NAMEIDX = {n: i for i, n in enumerate(NAMES)}
PATTERNS = [(re.compile(r'\b' + re.escape(n) + r'(?:s)?\b'), c)
            for n, c in {**{n: n for n in NAMES}, **ALIASES}.items()]


def categories(text):
    hits = [(m.start(), m.end(), c) for pattern, c in PATTERNS
            for m in pattern.finditer(str(text).lower())]
    chosen = []
    for start, end, name in sorted(hits, key=lambda h: -(h[1] - h[0])):
        if not any(start < b and end > a for a, b, _ in chosen):
            chosen.append((start, end, name))
    return tuple(sorted({NAMEIDX[n] for _, _, n in chosen}))


def write(path, records):
    if not records:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def rank_predict(views):
    order = np.argsort(-views, axis=-1, kind='stable')
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(4), order.shape), axis=-1)
    return rank.mean(-2).argmin(-1)


class Support:
    def __init__(self, pool):
        self.pool = pool
        self.cache = {}

    def parameters(self, positive, kind):
        key = (positive if kind == 'context64' else (), kind)
        if key not in self.cache:
            if kind == 'context64' and positive:
                # No target labels or paired gallery captions enter the reference.
                relevance = self.pool[:, positive].mean(1)
                ids = np.argpartition(relevance, -min(64, len(relevance)))[-64:]
                reference = self.pool[ids]
            else:
                reference = self.pool
            self.cache[key] = (reference.mean(0), np.maximum(reference.std(0), 1e-6))
        return self.cache[key]

    def score(self, image_scores, positive, negative, kind):
        if not positive and not negative:
            return np.zeros(image_scores.shape[:-1], np.float32)
        center, scale = self.parameters(positive, kind)
        terms = []
        for ids, sign in [(positive, 1.), (negative, -1.)]:
            if ids:
                margin = sign * (image_scores[..., ids] - center[list(ids)])
                tau = scale[list(ids)]
                terms.append(-tau * np.logaddexp(0., -margin / tau))
        return np.concatenate(terms, axis=-1).mean(-1)


def permutation_accuracy(scores, gt):
    # Direct scalar scores; tie policy audited over all 24 actual orders.
    correctness = []
    for perm in itertools.permutations(range(4)):
        perm = np.array(perm)
        p = perm[scores[:, perm].argmax(1)]
        correctness.append(p == gt)
    a = np.stack(correctness)
    return 100 * a.mean(), 100 * a.all(0).mean()


def mcq(concepts):
    results, selection = [], []
    for ds, key, csv_path in [('coco', 'c26576e2698b', ROOT / 'retrieval/COCO-MCQ.csv'),
                              ('voc', '4937dd29a65e', ROOT / 'coco_detector_correction/VOC2007-MCQ.csv')]:
        d = torch.load(ISSUE / f'outputs/step2_exclusion/{ds}_score_inputs.pt', weights_only=True)
        rows, pn = d['rows'], np.array(d['pn'])
        raw = d['views'].numpy().reshape(2, -1, 4).transpose(1, 0, 2)
        n = len(raw)
        gt = np.array([r['correct_answer'] for r in rows[::4]])
        qpaths = np.array([r['image_path'] for r in rows[::4]])
        paths = sorted({r['image_path'] for r in csv.DictReader(csv_path.open())})
        lookup = {p: i for i, p in enumerate(paths)}
        pooled = torch.load(ISSUE / f'scripts/cache_{ds}_original/pooled_{key}.pt', weights_only=True)
        obj = (pooled @ concepts.T).numpy()
        assert len(paths) == len(obj)
        support = Support(obj)
        pos = [categories(r['negsplit']['affirmed']) if r['caption_type'] != 'pure_negative' else () for r in rows]
        neg = [categories(r['negsplit']['negated']) if r['caption_type'] != 'positive_only' else () for r in rows]
        cost = {}
        for kind in ['global', 'context64']:
            values = np.array([support.score(obj[lookup[r['image_path']]], pos[i], neg[i], kind)
                               for i, r in enumerate(rows)]).reshape(n, 4)
            cost[kind] = values
        only_negated = np.array([bool(x) for x in neg]).reshape(n, 4)
        metadata = {}
        with (ISSUE / f'outputs/{ds}_original/pureneg_scores.csv').open() as f:
            for r in csv.DictReader(f):
                metadata[int(r['row_idx']) * 4 + int(r['cap_idx'])] = r
        floor_mask = np.zeros(n * 4, bool)
        floor_mask[pn] = [metadata[int(i)]['is_diff_floor'] == 'True' for i in pn]
        floor_mask = floor_mask.reshape(n, 4)
        evidence = d['affirmative']
        for fold in range(5):
            split = json.loads((ROOT / f'coco_detector_correction/{ds}_mcq_kfold_5/fold{fold}.json').read_text())
            val = np.zeros(n, bool)
            val[split['val_row_idx']] = True
            assert not set(qpaths[val]) & set(qpaths[~val])
            lo, hi = torch.quantile(evidence[torch.tensor(val[pn // 4])], torch.tensor([.02, .98])).tolist()
            v = raw.copy()
            reflected = np.clip(lo + hi - evidence.numpy(), lo, hi)
            for k, i in enumerate(pn):
                v[i // 4, :, i % 4] = reflected[k]
            floored = np.where(floor_mask[:, None, :], lo, v)
            for name, view in [('original_step1', v), ('original_naes', floored)]:
                pred = rank_predict(view)
                results.append(dict(dataset=ds, fold=fold, variant=name, lambda_value='',
                                    val_accuracy=100 * (pred[val] == gt[val]).mean(),
                                    test_accuracy=100 * (pred[~val] == gt[~val]).mean(), uniform_order_accuracy='', all_order_accuracy=''))
            anchor = raw.mean(1)
            for kind in ['global', 'context64']:
                for scope in ['shared', 'negated_only']:
                    c = cost[kind] * (only_negated if scope == 'negated_only' else 1)
                    accuracies = []
                    for weight in LAMBDAS:
                        pred = (anchor + weight * c).argmax(1)
                        accuracies.append(100 * (pred[val] == gt[val]).mean())
                        selection.append(dict(dataset=ds, fold=fold, variant=f'{kind}_{scope}', lambda_value=weight,
                                              val_accuracy=accuracies[-1]))
                    best = int(np.argmax(accuracies))
                    weight = LAMBDAS[best]
                    score = anchor + weight * c
                    uniform, robust = permutation_accuracy(score[~val], gt[~val])
                    pred = score.argmax(1)
                    results.append(dict(dataset=ds, fold=fold, variant=f'{kind}_{scope}', lambda_value=weight,
                                        val_accuracy=accuracies[best], test_accuracy=100 * (pred[~val] == gt[~val]).mean(),
                                        uniform_order_accuracy=uniform, all_order_accuracy=robust))
            print('MCQ', ds, fold, 'done', flush=True)
    write(OUT / 'mcq_folds.csv', results)
    write(OUT / 'mcq_validation_sweep.csv', selection)
    summary = []
    for ds in ['coco', 'voc']:
        for name in sorted({r['variant'] for r in results}):
            rr = [r for r in results if r['dataset'] == ds and r['variant'] == name]
            summary.append(dict(dataset=ds, variant=name, accuracy=np.mean([r['test_accuracy'] for r in rr]),
                                uniform_order_accuracy=np.mean([r['uniform_order_accuracy'] for r in rr]) if rr[0]['uniform_order_accuracy'] != '' else '',
                                selected_lambdas=json.dumps([r['lambda_value'] for r in rr])))
    write(OUT / 'mcq_summary.csv', summary)
    print('MCQ SUMMARY', json.dumps(summary), flush=True)


NEG_CUE = re.compile(r'\b(?:no|not|without|lacks?|lacking|absent|missing|neither|nor)\b|\b[a-z]+-free\b', re.I)


def query_claims(raw, affirmative):
    positive = categories(affirmative)
    negative = set()
    # Query text only. Annotation object-list columns are never consulted.
    for clause in re.split(r'[,;.]|\b(?:but|while|whereas|although|yet)\b', raw, flags=re.I):
        cue = NEG_CUE.search(clause)
        if not cue:
            continue
        # Post-negation constructions need the subject; pre-negation cues
        # need the following noun phrase. Bound a trailing affirmative clause.
        if cue.group().lower() in ['absent', 'missing', 'not']:
            text = clause
        else:
            text = clause[cue.start():]
        text = re.split(r'\b(?:featuring|showing|depicting|with)\b', text, maxsplit=1, flags=re.I)[0]
        negative.update(categories(text))
    # Avoid treating extraction remnants as affirmative versions of the
    # same denied object. This is a documented query-only heuristic.
    positive = tuple(i for i in positive if i not in negative)
    return positive, tuple(sorted(negative))



def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    concepts = torch.load(ISSUE / 'outputs/presence_calibration_factorial/concept_features.pt', weights_only=True).float()
    assert concepts.shape[0] == len(NAMES)
    mcq(concepts)


if __name__ == '__main__':
    main()
