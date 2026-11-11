"""Check evaluation entry-point imports via --help; no models or inference."""
import argparse
from pathlib import Path
import subprocess
import sys

ENTRIES = [
    'pipeline/core/scripts/compute_fresh_tables.py',
    'pipeline/core/scripts/retrieval_r5_and_rneg5.py',
    'pipeline/core/scripts/compute_table5_decomposer_quality.py',
    'pipeline/core/scripts/compute_table6_retrieval_decomposition.py',
    'pipeline/core/scripts/item1_crop_ablation.py',
    'pipeline/core/scripts/backbone_transfer_mcq.py',
    'pipeline/core/scripts/backbone_transfer_retrieval.py',
    'pipeline/core/scripts/latency_benchmark.py',
    'valse_negrefcocog/compute_paper_tables.py',
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    failed = []
    for entry in ENTRIES:
        result = subprocess.run([sys.executable, str(args.root.resolve() / entry), '--help'],
                                cwd=args.root, capture_output=True, text=True)
        print(f'{"PASS" if result.returncode == 0 else "FAIL"}: {entry}', flush=True)
        if result.returncode:
            print(result.stderr, flush=True)
            failed.append(entry)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
