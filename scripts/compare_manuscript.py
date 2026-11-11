"""Compare main-table CSVs with a supplied manuscript; never modify results."""
import argparse
import csv
from pathlib import Path
import re


def manuscript_rows(tex, label):
    block = tex.split('\\label{' + label + '}', 1)[1].split('\\end{table}', 1)[0]
    pattern = r'& (CLIP \(matched\)|NAES \(independent\)|NAES \(conditioned\)) & ([\s\S]*?)\\\\'
    rows = []
    for match in re.finditer(pattern, block):
        cells = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', match.group(2)).split('&')[1:]
        rows.append((match.group(1), [float(cell.strip()) for cell in cells]))
    return rows


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, help='defaults to results-root/validation')
    args = parser.parse_args()
    tex = args.manuscript.read_text()
    mcq, retrieval = manuscript_rows(tex, 'tab:mcq'), manuscript_rows(tex, 'tab:retrieval')
    if len(mcq) != 6 or len(retrieval) != 4:
        raise ValueError('Unexpected manuscript table structure; inspect parser before comparing')
    records = []

    def record(task, backbone, dataset, method, metric, paper, actual):
        records.append(dict(task=task, backbone=backbone, dataset=dataset, method=method,
                            metric=metric, paper=paper, observed=actual,
                            delta_pp=round(actual - paper, 8),
                            matches_displayed_precision=round(actual, 1) == paper))

    for row in read_csv(args.results_root / 'mcq/fresh_table1_table3.csv'):
        bb = row['backbone']
        method_i = 0 if row['method'].startswith('Plain') else (1 if 'independent' in row['method'] else 2)
        method, expected = mcq[(0 if bb == 'openai' else 3) + method_i]
        start = 0 if row['dataset'] == 'COCO-MCQ' else 4
        for metric, paper in zip(['Pos', 'Neg.-only', 'Hyb', 'Overall'], expected[start:start + 4]):
            record('MCQ', bb, row['dataset'], method, metric, paper, float(row[metric]))
    for bi, bb in enumerate(['openai', 'laion']):
        for row in read_csv(args.results_root / f'retrieval/{bb}/summary.csv'):
            start = 0 if row['dataset'] == 'COCO' else 4
            for mi, keys in enumerate([
                ['R1_original', 'R1_native_negated', 'R5_original', 'R5_native_negated'],
                ['R1_original', 'R1_corrected_negated', 'R5_original', 'R5_corrected_negated'],
            ]):
                method, expected = retrieval[bi * 2 + mi]
                for metric, key, paper in zip(['R@1', 'R-Neg@1', 'R@5', 'R-Neg@5'], keys, expected[start:start + 4]):
                    record('Retrieval', bb, row['dataset'], method, metric, paper, float(row[key]))
    out = args.out_dir or args.results_root / 'validation'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# Main-table manuscript comparison', '',
             'Delta is observed minus manuscript, in percentage points. Matching means equality after rounding to the manuscript’s one decimal. Original-caption retrieval is repeated across matched CLIP and NAES rows.', '',
             '| Task | Cells | Matching | Maximum absolute difference |', '|---|---:|---:|---:|']
    for task in ['MCQ', 'Retrieval']:
        group = [r for r in records if r['task'] == task]
        lines.append(f"| {task} | {len(group)} | {sum(r['matches_displayed_precision'] for r in group)} | {max(abs(r['delta_pp']) for r in group):.4f} |")
    mismatches = [r for r in records if not r['matches_displayed_precision']]
    lines += ['', '## Cells that differ at manuscript precision', '',
              '| Task | Backbone | Dataset | Method | Metric | Paper | Observed | Delta |',
              '|---|---|---|---|---|---:|---:|---:|']
    for r in mismatches:
        lines.append('| ' + ' | '.join([r['task'], r['backbone'], r['dataset'], r['method'], r['metric'],
                     f"{r['paper']:.1f}", f"{r['observed']:.6f}", f"{r['delta_pp']:+.6f}"]) + ' |')
    lines += ['', 'Execution and aggregate agreement do not establish clean-download reproducibility. Inspect protocol.json, gate_moments.csv, saved per-query outputs, and remaining mismatches. The manuscript and computed results were not modified.', '']
    (out / 'comparison.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
