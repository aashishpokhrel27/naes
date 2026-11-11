"""Reproduce Table 2 (tab:mcq) numbers for OpenAI CLIP / scratch decomposer,
entirely from the cached arrays shipped in release_package/cache -- no raw
COCO/VOC images needed. Averages accuracy over all 24 option permutations,
matching the paper's evaluation protocol (ecpr_review_controls.PERMS).

Shows one persistent progress bar per (dataset, scoring variant) pair,
advancing one step per MCQ question, so the log records real per-question
progress rather than a transient per-permutation bar.
"""
import itertools
import numpy as np
from tqdm import tqdm

import contextual_step1_eval as b
from fixed03_matched_mcq_inputs import load_matched

PERMS = [np.array(p) for p in itertools.permutations(range(4))]


def permuted_accuracy(views, gt, correct_type, desc, log_every=500):
    n = len(gt)
    correct_overall = np.zeros(n, dtype=np.float64)
    correct_by_type = {t: [] for t in ['positive_only', 'hybrid', 'pure_negative']}
    with tqdm(total=n, desc=desc, leave=True, mininterval=1.0) as bar:
        for q in range(n):
            qv = views[q:q + 1]
            hits = np.array([(p[b.rank_predict(qv[:, :, p])][0] == gt[q]) for p in PERMS])
            correct_overall[q] = hits.mean()
            correct_by_type[correct_type[q]].append(hits.mean())
            bar.update(1)
            if q % log_every == 0 or q == n - 1:
                running = 100 * correct_overall[:q + 1].mean()
                bar.set_postfix(running_acc=f"{running:.2f}%")
                # Plain newline-terminated checkpoint: survives piping/tee to a
                # log file, unlike tqdm's own \r-based bar redraws.
                print(f"[{desc}] {q + 1}/{n} questions  running_acc={running:.2f}%", flush=True)
    result = dict(overall=100 * correct_overall.mean())
    for t, vals in correct_by_type.items():
        result[t] = 100 * np.mean(vals) if vals else float('nan')
    return result


def main():
    for ds, n_expected in [('coco', 5914), ('voc', 5031)]:
        print(f"\n=== {ds.upper()} ===", flush=True)
        d = load_matched(ds)
        gt = d['inp']['gt']
        assert len(gt) == n_expected, (ds, len(gt), n_expected)
        correct_type = d['kinds'][np.arange(len(gt)), gt]
        for name, views in [('independent', d['stand']), ('conditioned', d['pool'])]:
            r = permuted_accuracy(views, gt, correct_type, desc=f"{ds} {name}")
            print(f"{ds:5s} {name:12s} overall={r['overall']:.2f}  "
                  f"pos={r['positive_only']:.1f}  hyb={r['hybrid']:.1f}  "
                  f"neg={r['pure_negative']:.1f}", flush=True)


if __name__ == '__main__':
    main()
