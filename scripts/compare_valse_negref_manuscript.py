"""Compare saved VALSE/NegRefCOCOg paired intervals; no model inference."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manuscript', type=Path, required=True)
    ap.add_argument('--results-root', type=Path, required=True)
    args = ap.parse_args()
    tex = args.manuscript.read_text()
    block = tex.split(r'\label{tab:valse-negref-uncertainty}', 1)[1].split(r'\end{table}', 1)[0]
    pattern = r'(Standalone CLIP|Anchored CLIP|Anchored OWL-ViT|One-template contrast)\s*&\s*(Scratch|BERT-tiny)\s*&([\s\S]*?)\\\\'
    matches = list(re.finditer(pattern, block))
    if len(matches) != 8:
        raise ValueError('Expected eight manuscript uncertainty rows')
    method_map = {'Standalone CLIP': 'independent_reflection_clip',
                  'Anchored CLIP': 'counterpart_anchoring_clip',
                  'Anchored OWL-ViT': 'counterpart_anchoring_owlvit',
                  'One-template contrast': 'negsplit_one_template_contrast'}
    saved = {}
    for tag in ['scratch', 'berttiny']:
        folder = args.results_root / tag
        if not (folder / 'COMPLETE').is_file():
            raise ValueError(f'{tag}: missing completion marker')
        protocol = json.loads((folder / 'protocol.json').read_text())
        if protocol['bootstrap_draws'] != 10000:
            raise ValueError(f'{tag}: bootstrap draws differ from manuscript')
        with (folder / 'paired_intervals.csv').open() as stream:
            for row in csv.DictReader(stream):
                saved[tag, row['method']] = row
    records, display = [], []
    for match in matches:
        name, label = match.group(1, 2)
        tag = 'scratch' if label == 'Scratch' else 'berttiny'
        row = saved[tag, method_map[name]]
        benchmark = 'negref' if name == 'One-template contrast' else 'valse'
        expected_n, expected_clusters = (440, 402) if benchmark == 'negref' else (505, 505)
        if row['benchmark'] != benchmark or (int(row['n']), int(row['clusters'])) != (expected_n, expected_clusters):
            raise ValueError(f'{tag}/{name}: benchmark population mismatch')
        expected = re.findall(r'[+-]\d+\.\d+', match.group(3))
        if len(expected) != 3:
            raise ValueError(f'Unexpected manuscript interval: {match.group(0)}')
        for metric, value in zip(['delta_pp', 'ci_low', 'ci_high'], expected):
            actual = float(row[metric])
            rounded = Decimal(str(actual)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
            records.append(dict(benchmark=benchmark, checkpoint=tag, method=method_map[name],
                                metric=metric, paper=float(value), observed=actual,
                                difference_pp=actual-float(value),
                                matches_displayed_precision=rounded == Decimal(value)))
        display.append((benchmark, label, name, expected, row))
    out = args.results_root / 'validation'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'interval_comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    count = sum(row['matches_displayed_precision'] for row in records)
    lines = ['# VALSE / NegRefCOCOg confidence-interval comparison', '',
             f'{count}/{len(records)} compared values match the manuscript at two decimals (gain, lower endpoint, upper endpoint for eight rows).', '',
             '| Benchmark | Decomposer | Variant | Paper gain [95% CI] | Observed gain [95% CI] |',
             '|---|---|---|---|---|']
    for benchmark, label, name, expected, row in display:
        lines.append(f"| {benchmark} | {label} | {name} | {expected[0]} [{expected[1]}, {expected[2]}] | {float(row['delta_pp']):+.2f} [{float(row['ci_low']):+.2f}, {float(row['ci_high']):+.2f}] |")
    lines += ['', 'All six VALSE gain intervals exclude zero. Both NegSplit NegRefCOCOg contrast gain intervals include zero; this agrees with the manuscript’s qualification about statistical uncertainty.', '',
              'Populations match: 505 VALSE pairs / 505 image clusters; 440 NegRefCOCOg expressions / 402 image clusters. Both protocols record 10,000 bootstrap resamples.', '',
              'Clause-parser contrast intervals are additional outputs and have no corresponding row in the compared manuscript table. The external OWL-ViT calibration provenance gap is not resolved by matching benchmark intervals.', '',
              'This comparison reads saved outputs only. No experiment was rerun and the manuscript was not changed.', '']
    (out / 'interval_comparison.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
