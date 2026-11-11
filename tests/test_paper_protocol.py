"""CPU checks for fixed-weight correction and training-fold gate isolation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline/core/scripts'))
from paper_protocol import fixed_mcq_correction, global_reference
from laion2b_mcq_hybrid import apply_hybrid
import retrieval_r5_and_rneg5 as retrieval


class PaperProtocolTests(unittest.TestCase):
    def test_mcq_training_moments_and_inactive_options(self):
        rng = np.random.default_rng(42)
        native = rng.normal(.25, .04, (20, 2, 4)).astype('float32')
        base = native + .01
        evidence = np.full((20, 4), np.nan)
        evidence[:, 1] = rng.uniform(.1, .3, 20)
        folds = np.arange(20) % 5
        boundary = global_reference('openai')
        corrected, records = fixed_mcq_correction(base, native, evidence, folds, boundary)
        for row in records:
            train = folds != row['fold']
            mask = np.broadcast_to((train[:, None] & np.isfinite(evidence))[:, None, :], native.shape)
            self.assertEqual(row['mu'], float(native[mask].mean()))
            self.assertEqual(row['sd'], float(native[mask].std()))
            expected = apply_hybrid(base[~train], evidence[~train], .3, row['mu'], row['sd'], boundary)
            np.testing.assert_array_equal(corrected[~train], expected)
        inactive = ~np.isfinite(evidence)
        np.testing.assert_array_equal(corrected.transpose(0, 2, 1)[inactive], base.transpose(0, 2, 1)[inactive])
        changed = native.copy()
        changed[folds == 0] = 100
        _, other = fixed_mcq_correction(base, changed, evidence, folds, boundary)
        self.assertEqual(records[0], other[0])

    def test_retrieval_matches_full_matrix_fixed_formula(self):
        torch.manual_seed(7)
        n, gallery_n, width = 10, 60, 8
        gallery = F.normalize(torch.randn(gallery_n, width), dim=-1)
        view0 = F.normalize(torch.randn(n, width), dim=-1)
        view1 = F.normalize(torch.randn(n, width), dim=-1)
        denied = F.normalize(torch.randn(1, width), dim=-1)
        parsed = [dict(route='hybrid', affirmed=f'core{i}', neg_obj='cat') for i in range(n)]
        folds, targets = np.arange(n) % 5, np.arange(n)
        scores = torch.stack([view0 @ gallery.T, view1 @ gallery.T], dim=1)
        top = scores.mean(1).topk(50, dim=-1).indices
        short = scores.gather(2, top[:, None].expand(-1, 2, -1))
        evidence = (gallery[top] * denied[0]).sum(-1)
        expected = scores.clone()
        boundary = .21472659994783683
        for fold in range(5):
            train = torch.as_tensor(folds != fold)
            held = torch.as_tensor(np.flatnonzero(folds == fold))
            mu = torch.stack([short[train, v].mean() for v in range(2)])
            sd = torch.stack([short[train, v].std().clamp_min(1e-6) for v in range(2)])
            adjusted = short[held] + .3 * (boundary - evidence[held])[:, None] * torch.sigmoid(
                (short[held] - mu[None, :, None]) / sd[None, :, None])
            expected[held] = expected[held].scatter(2, top[held, None].expand(-1, 2, -1), adjusted)
        fused = (retrieval.dense(expected[:, 0]) + retrieval.dense(expected[:, 1])) / 2
        wanted = ((fused < fused.gather(1, torch.tensor(targets)[:, None])).sum(1) + 1).numpy()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(retrieval, 'parse_captions', return_value=parsed), patch.object(
                retrieval, 'encode_texts', side_effect=[view0, view1, denied]):
                retrieval.negated_leak_free('synthetic', ['caption'] * n, targets, folds,
                                          gallery, None, None, None, None, boundary, 'cpu', tmp)
            saved = np.load(Path(tmp) / 'negated_ranks.npz')
            np.testing.assert_array_equal(saved['corrected'], wanted)

    def test_retrieval_no_hybrids_keeps_base(self):
        torch.manual_seed(8)
        gallery = F.normalize(torch.randn(6, 8), dim=-1)
        views = F.normalize(torch.randn(5, 8), dim=-1)
        parsed = [dict(route='positive', affirmed='scene', neg_obj='') for _ in range(5)]
        with patch.object(retrieval, 'parse_captions', return_value=parsed), patch.object(
            retrieval, 'encode_texts', side_effect=[views, views]):
            base, corrected = retrieval.negated_leak_free('no hybrids', ['scene'] * 5,
                np.arange(5), np.arange(5), gallery, None, None, None, None, .2, 'cpu')
        self.assertEqual(base, corrected)


if __name__ == '__main__':
    unittest.main()
