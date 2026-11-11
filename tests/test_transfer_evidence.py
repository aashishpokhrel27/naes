"""Regression for flat-option versus question indexing; requires only NumPy."""
import ast
from pathlib import Path
import unittest

import numpy as np


class TransferEvidenceTests(unittest.TestCase):
    def test_each_question_uses_its_actual_image(self):
        source = Path(__file__).resolve().parents[1] / 'pipeline/core/scripts/backbone_transfer_mcq.py'
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'denied_phrase_evidence')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        images = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        # Two questions, both with repeated flat option indices; the second
        # question's image is deliberately not the first image in the bank.
        indices = np.array([0] * 4 + [2] * 4)
        phrases = ['cat', '', 'cat', ''] * 2
        evidence = namespace['denied_phrase_evidence'](images, indices, phrases,
                                                      np.array([[1., 0.]]), {'cat': 0})
        np.testing.assert_array_equal(evidence[:, [0, 2]], [[1., 1.], [-1., -1.]])
        self.assertTrue(np.isnan(evidence[:, [1, 3]]).all())


if __name__ == '__main__':
    unittest.main()
