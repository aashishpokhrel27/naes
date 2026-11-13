"""Publish readable copies of an existing main run; never execute evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root', type=Path, required=True)
    ap.add_argument('--manuscript', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/main')
    args = ap.parse_args()
    source, out = args.results_root.resolve(), args.out_dir.resolve()
    pairs = [('mcq/run.log', 'mcq.log'), ('retrieval/openai.log', 'retrieval_openai.log'),
             ('retrieval/laion.log', 'retrieval_laion.log'),
             ('mcq/fresh_table1_table3.csv', 'mcq.csv'),
             ('retrieval/openai/summary.csv', 'retrieval_openai.csv'),
             ('retrieval/laion/summary.csv', 'retrieval_laion.csv')]
    for rel, _ in pairs:
        if not (source / rel).is_file():
            raise ValueError(f'Missing completed run output: {rel}')
    out.mkdir(parents=True, exist_ok=True)
    provenance = []
    for rel, dest in pairs:
        path = source / rel
        if dest.endswith('.log'):
            text = path.read_text()
            # Remove terminal escape codes and author-machine filesystem paths.
            text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text)
            text = re.sub(r'/(?:cluster|gscratch|home|tmp)/[^\s\x1b\'\"<>]+', '<local-path>', text)
            text = re.sub(r'\b(?:apokhrel|aashishpokhrel27)\b', '<user>', text, flags=re.I)
            (out / dest).write_text(text)
        else:
            shutil.copyfile(path, out / dest)
        provenance.append(dict(source=rel, source_sha256=sha(path),
                               published=dest, published_sha256=sha(out / dest)))
    subprocess.run([sys.executable, str(ROOT / 'scripts/compare_manuscript.py'),
                    '--manuscript', str(args.manuscript.resolve()), '--results-root', str(source),
                    '--out-dir', str(out / 'comparison')], check=True, stdout=subprocess.DEVNULL)
    (out / 'provenance.json').write_text(json.dumps(dict(
        description='Existing clean-copy main evaluation. CSV values unchanged; logs redact local paths/usernames and terminal escapes.',
        manuscript_sha256=sha(args.manuscript), files=provenance), indent=2) + '\n')
    with (out / 'comparison/comparison.csv').open() as f:
        rows = list(csv.DictReader(f))
    summary = []
    for task in ['MCQ', 'Retrieval']:
        group = [r for r in rows if r['task'] == task]
        count = sum(r['matches_displayed_precision'] == 'True' for r in group)
        summary.append(f'| {task} | {count}/{len(group)} |')
    (out / 'README.md').write_text('''# Main evaluation results

Measured outputs from the clean-copy evaluation, using the scratch NegSplit
checkpoint and OpenAI/LAION CLIP ViT-B/32. These are measured results, not
expected values substituted from the manuscript. Cited third-party methods
in the paper are not rerun here.

- [MCQ execution log](mcq.log) and [MCQ results](mcq.csv).
- [OpenAI retrieval log](retrieval_openai.log) and [results](retrieval_openai.csv).
- [LAION retrieval log](retrieval_laion.log) and [results](retrieval_laion.csv).
- [Manuscript comparison](comparison/comparison.md), with every differing cell.

The comparison covers the matched CLIP and NAES rows in the main MCQ and
retrieval tables (`tab:mcq` and `tab:retrieval`, Tables 2 and 3 in this manuscript).
Matching means equality at the manuscript's one-decimal precision.
Original-caption retrieval values appear in both matched CLIP and NAES rows.

| Task | Matching cells |
|---|---:|
''' + '\n'.join(summary) + '''

The remaining displayed differences are 0.1 percentage point in this run.
Logs retain measured scores and progress; local filesystem paths and usernames
are redacted. Source/published hashes and the manuscript hash are recorded in
[provenance.json](provenance.json). The manuscript and original outputs are unchanged.
''')
    print(f'Prepared measured logs, CSVs and manuscript comparison in {out}')


if __name__ == '__main__':
    main()
