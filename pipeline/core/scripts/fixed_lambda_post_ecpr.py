"""Shared replay helper for current fixed-lambda MCQ diagnostic runs."""
import pandas as pd
import numpy as np
import contextual_step1_eval as b
from laion2b_mcq_hybrid import apply_hybrid

LAMBDA = 0.3
PARAMS = b.ISSUE / 'outputs/mcq_paper_hybrid_grounded/folds.csv'

def fixed_after_ecpr(ecpr_scores, evidence, fold_ids, dataset, mode, boundary):
    """Apply the paper's fixed signed correction to NAES-resolved hybrid scores."""
    params = pd.read_csv(PARAMS)
    params = params[(params.backbone == 'openai') & (params.checkpoint == 'scratch') &
                    (params.dataset == dataset) & (params['mode'] == mode)]
    assert len(params) == 5, (dataset, mode, len(params))
    out = np.array(ecpr_scores, copy=True)
    for row in params.itertuples():
        mask = fold_ids == row.fold
        out[mask] = apply_hybrid(out[mask], evidence[mask], LAMBDA,
                                 float(row.mu), float(row.sd), boundary)
    return out
