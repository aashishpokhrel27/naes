"""Shared fixed-weight manuscript protocol, with no benchmark-answer fitting."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).resolve().parents[3] / 'configs/paper_calibration.json'
LAMBDA = 0.3


def global_reference(backbone, calibration=CALIBRATION):
    return float(json.loads(Path(calibration).read_text())[backbone]['threshold'])


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_metadata(checkpoint):
    import PIL
    import torch

    checkpoint = Path(checkpoint)
    return dict(python=platform.python_version(), torch=torch.__version__,
                pillow=PIL.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                checkpoint_sha256={str(p.relative_to(checkpoint)): file_sha256(p)
                                   for p in sorted(checkpoint.rglob('*')) if p.is_file()})


def require_inputs(inputs):
    """Report all missing prerequisites before loading any model."""
    missing = [f'{name}: {path or "supply the corresponding CLI argument"}'
               for name, path in inputs.items() if not path or not Path(path).exists()]
    if missing:
        raise SystemExit('Missing required inputs:\n  ' + '\n  '.join(missing))
    for name, path in inputs.items():
        print(f'[input OK] {name}: {path}', flush=True)


def checkpoint_inputs(name, path):
    if not path:
        return {name: None}
    path = Path(path)
    inputs = {f'{name}/{filename}': path / filename
              for filename in ['negsplit.pt', 'negsplit_meta.json', 'tokenizer.json']}
    tokenizer = path / 'tokenizer.json'
    if tokenizer.is_file() and json.loads(tokenizer.read_text()).get('kind') == 'wordpiece_pruned':
        inputs[f'{name}/base_tokenizer'] = path / 'base_tokenizer'
    return inputs


def paired_cluster_interval(delta, groups, draws=10000, seed=20261006):
    """Paired percentile bootstrap; resample source clusters, not captions."""
    delta, groups = np.asarray(delta, dtype=float), np.asarray(groups)
    if len(delta) == 0 or len(delta) != len(groups) or draws < 1:
        raise ValueError('Nonempty paired observations and positive bootstrap draws required')
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 256):
        pick = rng.integers(0, len(counts), (min(256, draws - start), len(counts)))
        samples.append(100 * sums[pick].sum(1) / counts[pick].sum(1))
    return np.percentile(np.concatenate(samples), [2.5, 97.5])


def fixed_mcq_correction(base, native, evidence, folds, boundary):
    """Use unlabeled, eligible training-fold crop-native scores for gate moments.

    Matches mcq_paper_hybrid_grounded.select's moments without selecting lambda
    or loading moments from a different encoder/checkpoint's historical run.
    """
    from laion2b_mcq_hybrid import apply_hybrid

    if base.shape != native.shape or evidence.shape != (len(base), base.shape[-1]):
        raise ValueError('MCQ score/evidence shapes do not agree')
    if set(np.unique(folds)) != set(range(5)):
        raise ValueError('Every question must belong to exactly one of five folds')
    eligible = np.isfinite(evidence)
    corrected = np.array(base, dtype=np.float64, copy=True)
    records = []
    for fold in range(5):
        train = folds != fold
        mask = np.broadcast_to((train[:, None] & eligible)[:, None, :], native.shape)
        values = native[mask]
        if not len(values):
            raise ValueError(f'No eligible MCQ training scores for fold {fold}')
        mu, sd = float(values.mean()), max(float(values.std()), 1e-6)
        val = ~train
        corrected[val] = apply_hybrid(base[val], evidence[val], LAMBDA, mu, sd, boundary)
        records.append(dict(fold=fold, mu=mu, sd=sd, n_scores=len(values), lambda_fixed=LAMBDA))
    return corrected, records
