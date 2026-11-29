"""Three-step NAES control at fixed lambda=.3, using matched current evidence.

The pool center and denied-object values for the intermediate control are
computed from the same externally calibrated crop-centered evidence bank used
to produce the official NAES endpoints. The script replays both uncorrected
NAES endpoints and both post-NAES fixed-lambda endpoints before evaluating the
intermediate. Any mismatch aborts the run instead of emitting reportable rows.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contextual_step1_eval as b
from fixed_lambda_post_naes import fixed_after_naes
from naes_review_controls import score as naes_score
from research_next import calibrated_evidence

ISSUE = b.ISSUE
ROOT = b.ROOT
OUT = ISSUE / 'outputs/naes_design_control_fixed_lambda'
SOURCE = ISSUE / 'outputs/poolfree_research/openai_scratch/inputs'
REF = ISSUE / 'outputs/research_next/openai/grounded_reference'
RESEARCH = ISSUE / 'outputs/research_next/openai'
FINAL = ISSUE / 'outputs/mcq_fixed_lambda_03'
LAMBDA = 0.3
PERMS = [np.asarray(p, dtype=int) for p in itertools.permutations(range(4))]


def uniform_question_accuracy(scores, gt):
    per_order = []
    for p in PERMS:
        # Reordering candidates also reorders stable tie priority.
        pred_local = b.rank_predict(scores[:, :, p])
        per_order.append(p[pred_local] == gt)
    return np.stack(per_order).mean(axis=0)


def cluster_ci(delta, clusters, draws=10000, seed=20261027):
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    out = np.empty(draws, dtype=float)
    for i in range(draws):
        ix = rng.integers(0, len(sums), len(sums))
        out[i] = 100 * sums[ix].sum() / counts[ix].sum()
    return float(np.quantile(out, .025)), float(np.quantile(out, .975))


def pool_center(kinds, pos, neg, obj):
    union = set()
    for j, kind in enumerate(kinds):
        if kind != 'pure_negative':
            union.update(pos[j])
        if kind != 'positive_only':
            union.update(neg[j])
    if not union:
        return None
    values = np.asarray([obj[k] for k in sorted(union)], dtype=float)
    if not np.isfinite(values).all():
        return None
    return float(values.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result_rows, interval_rows, manifests = [], [], []
    for ds in ('coco', 'voc'):
        inp = torch.load(SOURCE / f'{ds}_inputs.pt', map_location='cpu', weights_only=False)
        gt = np.asarray(inp['gt'], dtype=int)
        n = len(gt)
        # Metadata order is the official question order; question-level image
        # paths map each row into the saved per-image NAES evidence bank.
        stand_base = np.load(REF / f'scratch_{ds}_scores.npz')['crops_embedding_matched']
        pool_base = np.load(REF / f'scratch_{ds}_pool.npz')['scores']
        fold_ids = np.load(ISSUE / f'outputs/mcq_paper_hybrid_grounded/openai/scratch_{ds}_scores.npz')['fold']
        evidence = np.asarray(inp['denied_evidence'])
        c = float(inp['boundary'])

        # IMPORTANT: inp['objects'] contains global-image concept similarities.
        # NAES endpoints use crop-centered evidence mapped onto the CC3M
        # calibrated reference scale. Use that exact bank for h and each
        # denied-object term so the intermediate differs only in its center.
        raw_bank = np.load(RESEARCH / f'{ds}_evidence.npz')['crop_centered']
        fit = json.loads((RESEARCH / 'calibrators.json').read_text())['crop_centered']
        reference = json.loads((REF / 'calibrators.json').read_text())['crops']
        paths = sorted(set(inp['image_paths']))
        path_to_idx = {p: i for i, p in enumerate(paths)}
        qi = np.asarray([path_to_idx[p] for p in inp['image_paths']], dtype=int)
        if len(paths) != len(raw_bank):
            raise AssertionError((ds, 'image/evidence count mismatch', len(paths), len(raw_bank)))
        objects = calibrated_evidence(raw_bank[qi], fit, reference)

        # First verify the exact base NAES scorer reproduces the official
        # standalone and candidate-conditioned score tensors.
        native = np.load(RESEARCH / f'scratch/{ds}_scores.npz')['affirm_crops_native']
        kinds, pos, neg = np.asarray(inp['kinds']), inp['pos'], inp['neg']
        replay_stand = naes_score(native, kinds, pos, neg, objects, reference['threshold'], 'standalone')
        replay_pool = naes_score(native, kinds, pos, neg, objects, reference['threshold'], 'current')
        base_err_stand = float(np.max(np.abs(replay_stand - stand_base)))
        base_err_pool = float(np.max(np.abs(replay_pool - pool_base)))
        if max(base_err_stand, base_err_pool) > 3e-6:
            raise AssertionError((ds, 'NAES base replay failed', base_err_stand, base_err_pool))

        stand = fixed_after_naes(stand_base, evidence, fold_ids, ds, 'standalone', c)
        candidate = fixed_after_naes(pool_base, evidence, fold_ids, ds, 'pool', c)
        # Replay the official current-method endpoints exactly before deriving
        # the intermediate control.
        official_stand = np.load(FINAL / f'openai_scratch_{ds}_standalone.npz')
        official_pool = np.load(FINAL / f'openai_scratch_{ds}_pool.npz')
        err_stand = float(np.max(np.abs(stand - official_stand['scores'])))
        err_pool = float(np.max(np.abs(candidate - official_pool['scores'])))
        if max(err_stand, err_pool) > 2e-7:
            raise AssertionError((ds, err_stand, err_pool))

        # Step 2 changes only the center used by the standalone per-candidate
        # reflection. Hybrid and positive entries remain the pool-pipeline
        # scores; the same post-NAES fixed-.3 correction is applied afterward.
        step2_base = np.array(pool_base, copy=True)
        reflected = 0
        for q in range(n):
            h = pool_center(kinds[q], pos[q], neg[q], objects[q])
            if h is None:
                continue
            for j in range(4):
                if kinds[q, j] != 'pure_negative':
                    continue
                denied = tuple(dict.fromkeys(neg[q][j]))
                if not denied or not np.isfinite(objects[q, list(denied)]).all():
                    continue
                step2_base[q, :, j] = h + min(h - float(objects[q, k]) for k in denied)
                reflected += 1
        step2 = fixed_after_naes(step2_base, evidence, fold_ids, ds, 'pool', c)

        scores = {'standalone': stand, 'pool_centered': step2, 'candidate_conditioned': candidate}
        acc = {name: uniform_question_accuracy(s, gt) for name, s in scores.items()}
        for name in scores:
            result_rows.append(dict(dataset=ds, method=name, questions=n,
                                    accuracy_pct=100 * acc[name].mean(),
                                    reflected_negation_only_options=reflected if name == 'pool_centered' else None,
                                    endpoint_max_abs_replay_error=(err_stand if name == 'standalone' else err_pool if name == 'candidate_conditioned' else None)))
            np.savez_compressed(OUT / f'{ds}_{name}.npz', scores=scores[name], question_accuracy=acc[name], gt=gt)
        for left, right in [('pool_centered', 'standalone'),
                            ('candidate_conditioned', 'pool_centered'),
                            ('candidate_conditioned', 'standalone')]:
            delta = acc[left] - acc[right]
            lo, hi = cluster_ci(delta, np.asarray(inp['image_paths']))
            interval_rows.append(dict(dataset=ds, comparison=f'{left} - {right}',
                                      difference_pp=100 * delta.mean(), ci_low=lo, ci_high=hi))
        manifests.append(dict(dataset=ds, n=n, lambda_fixed=LAMBDA,
                              official_standalone_base_max_abs_error=base_err_stand,
                              official_candidate_base_max_abs_error=base_err_pool,
                              official_standalone_max_abs_error=err_stand,
                              official_candidate_max_abs_error=err_pool,
                              cluster='image_path', bootstrap_draws=10000,
                              reflected_options=reflected,
                              pool_center='mean externally calibrated crop-centered concept evidence over the union of affirmed and denied concepts; same evidence bank and scale as NAES endpoints',
                              step2='standalone min-over-denied reflection centered at candidate-pool mean; hybrids retain current post-NAES corrected scores',
                              object_evidence_source=str(RESEARCH / f'{ds}_evidence.npz') + ':crop_centered, mapped with the saved crop_centered and crops calibrators',
                              metadata_source=str(SOURCE / f'{ds}_inputs.pt')))
    pd.DataFrame(result_rows).to_csv(OUT / 'results.csv', index=False)
    pd.DataFrame(interval_rows).to_csv(OUT / 'paired_intervals.csv', index=False)
    (OUT / 'VALIDATION.json').write_text(json.dumps(dict(passed=True, lambda_fixed=LAMBDA, datasets=manifests), indent=2) + '\n')
    print(pd.DataFrame(result_rows).to_string(index=False))
    print(pd.DataFrame(interval_rows).to_string(index=False))


if __name__ == '__main__':
    main()
