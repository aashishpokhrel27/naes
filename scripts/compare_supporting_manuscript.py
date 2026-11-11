"""Compare saved supporting evaluations to manuscript tables; no model inference."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sys


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def block(tex, label):
    return re.split(r'\\end\{(?:wraptable|table)\}', tex.split('\\label{' + label + '}', 1)[1], 1)[0]


def clean(text):
    text = re.sub(r'\\cellcolor\{[^{}]*\}', '', text)
    while re.search(r'\\(?:textbf|textcolor)\{', text):
        previous = text
        text = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', text)
        text = re.sub(r'\\textcolor\{[^{}]*\}\{([^{}]*)\}', r'\1', text)
        if text == previous:
            break
    return text


def numbers(text):
    return re.findall(r'[+-]?\d+(?:\.\d+)?', clean(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manuscript', type=Path, required=True)
    ap.add_argument('--results-root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, help='comparison output directory; defaults to results-root/validation')
    args = ap.parse_args()
    tex = args.manuscript.read_text()
    root = args.results_root
    records = []

    def record(table, backbone, dataset, method, metric, expected, observed):
        expected_text = str(expected)
        digits = len(expected_text.partition('.')[2])
        rounded = Decimal(str(observed)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
        records.append(dict(table=table, backbone=backbone, dataset=dataset, method=method,
                            metric=metric, paper=float(expected), observed=float(observed),
                            delta_pp=float(observed) - float(expected),
                            matches_displayed_precision=rounded == Decimal(expected_text)))

    quality_map = {'Lexical parser': 'lexical_parser', 'HMM': 'hmm_count_viterbi',
                   'spaCy': 'spacy_trf_fixed_wrapper', 'DeBERTa cascade': 'deberta_rules_cascade',
                   'NegSplit (scratch)': 'negsplit_scratch', 'NegSplit (BERT)': 'negsplit_berttiny'}
    quality = {r['system']: r for r in read_csv(root / 'decomposer_quality/table5_decomposer_quality.csv')}
    qb = block(tex, 'tab:decomposer-quality')
    for display, key in quality_map.items():
        match = re.search(re.escape(display) + r'\s*&([\s\S]*?)\\\\', qb)
        if not match:
            raise ValueError(f'Missing manuscript quality row {display}')
        values = numbers(match.group(1))
        metrics = ['route_accuracy', 'route_macro_f1', 'negated_span_f1', 'negated_span_em',
                   'denied_object_f1', 'denied_object_em']
        if len(values) != (4 if key == 'deberta_rules_cascade' else 6):
            raise ValueError(f'Unexpected quality values for {display}: {values}')
        for metric, expected in zip(metrics, values):
            record('decomposer-quality', '', 'gold400', display, metric, expected, quality[key][metric])
    crop_expected = {}
    cb = block(tex, 'tab:crop-ablation')
    for match in re.finditer(r'(?:^|\n)(A|B|C0|C|D|D2|E)\s*&([\s\S]*?)\\\\', cb):
        cells = match.group(2).split('&')[1:]
        if len(cells) != 12:
            raise ValueError(f'Unexpected crop-ablation row {match.group(1)}')
        crop_expected[match.group(1)] = cells
    if len(crop_expected) != 7:
        raise ValueError('Expected all seven crop-ablation rows')
    ci_display = []
    for ds, start in [('coco', 0), ('voc', 6)]:
        folder = root / f'mcq_ablation/openai/scratch/{ds}'
        rows = read_csv(folder / 'ladder.csv')
        by_id = {r['row'].split('_')[0]: r for r in rows}
        for key, cells in crop_expected.items():
            expected = cells[start:start + 6]
            row = by_id[key]
            for metric, cell in zip(['positive', 'hybrid', 'negative', 'uniform'], expected[:4]):
                record('crop-ablation', 'openai', ds, key, metric, numbers(cell)[0], row[metric])
        for row in read_csv(folder / 'adjacent_deltas.csv'):
            if row['type'] != 'overall':
                continue
            before, after = [part.split('_')[0] for part in row['comparison'].split(' -> ')]
            expected = crop_expected[after][start:start + 6]
            values = numbers(expected[4]) + numbers(expected[5])
            for metric, value in zip(['delta_pp', 'ci_low', 'ci_high'], values):
                record('crop-ablation-CI', 'openai', ds, f'{before}->{after}', metric, value, row[metric])
            ci_display.append((ds, f'{before}->{after}', values, row))
    rb = block(tex, 'tab:retrieval-decomposition')
    method_map = {('Full caption', '1', '--'): 'raw_RNeg_one_template',
                  ('Full caption', '2', '--'): 'raw_RNeg_two_template_rank_fusion',
                  ('Affirm. remainder', '1', '--'): 'affirmed_RNeg_one_template',
                  ('Affirm. remainder', '2', '--'): 'affirmed_RNeg_two_template_rank_fusion',
                  ('Affirm. remainder', '2', 'Yes'): 'fixed03_RNeg_two_template_rank_fusion'}
    retrieval = read_csv(root / 'retrieval_ablation/openai/scratch/results.csv')
    matches = list(re.finditer(r'(Full caption|Affirm\. remainder)\s*&\s*([12])\s*&\s*(--|Yes)\s*&([\s\S]*?)\\\\', rb))
    if len(matches) != 5:
        raise ValueError('Expected five retrieval-ablation rows')
    for match in matches:
        method = method_map[match.group(1, 2, 3)]
        values = numbers(match.group(4))
        if len(values) != 4:
            raise ValueError(f'Unexpected retrieval row {method}')
        for di, ds in enumerate(['coco', 'msrvtt']):
            row = next(r for r in retrieval if r['dataset'] == ds and r['method'] == method)
            for metric, expected in zip(['RNeg@1', 'RNeg@5'], values[di * 2:di * 2 + 2]):
                record('retrieval-decomposition', 'openai', ds, method, metric, expected, row[metric])

    # Compare the manuscript's uncorrected decomposition+fusion intervals using
    # saved per-query ranks. This is analysis of existing outputs, not inference.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline/core/scripts'))
    import numpy as np
    from paper_protocol import paired_cluster_interval
    ub = block(tex, 'tab:retrieval-uncertainty')
    uncertainty = list(re.finditer(r'(COCO|MSR-VTT)?\s*&\s*R-Neg@([15])\s*&([\s\S]*?)\\\\', ub))
    dataset = None
    for match in uncertainty:
        if match.group(1):
            dataset = 'coco' if match.group(1) == 'COCO' else 'msrvtt'
        values = numbers(match.group(3))
        if len(values) != 3:
            raise ValueError('Unexpected retrieval uncertainty row')
        saved = np.load(root / f'retrieval_ablation/openai/scratch/{dataset}_ranks.npz')
        k = int(match.group(2))
        delta = (saved['affirmed_RNeg_two_template_rank_fusion'] <= k).astype(float) - (saved['raw_RNeg_one_template'] <= k)
        lo, hi = paired_cluster_interval(delta, saved['groups'])
        for metric, expected, actual in zip(['delta_pp', 'ci_low', 'ci_high'], values, [100 * delta.mean(), lo, hi]):
            record('retrieval-uncertainty', 'openai', dataset, f'R-Neg@{k} affirmed-two minus raw-one', metric, expected, actual)
    if len(uncertainty) != 4:
        raise ValueError('Expected four retrieval-uncertainty rows')

    out = args.out_dir or root / 'validation'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# Supporting-table comparison with manuscript', '',
             'Observed minus manuscript in percentage points. Rounding uses decimal half-up at each manuscript cell’s precision to distinguish formatting ties from numerical differences. No manuscript or computed scores were changed.', '',
             '| Table | Compared cells | Matching displayed precision | Maximum absolute difference |',
             '|---|---:|---:|---:|']
    for table in dict.fromkeys(r['table'] for r in records):
        group = [r for r in records if r['table'] == table]
        lines.append(f"| {table} | {len(group)} | {sum(r['matches_displayed_precision'] for r in group)} | {max(abs(r['delta_pp']) for r in group):.4f} |")
    lines += ['', '## Decomposer quality', '', '| System | Metric | Paper | Observed | Delta |', '|---|---|---:|---:|---:|']
    for r in records:
        if r['table'] == 'decomposer-quality' and not r['matches_displayed_precision']:
            lines.append(f"| {r['method']} | {r['metric']} | {r['paper']:.1f} | {r['observed']:.4f} | {r['delta_pp']:+.4f} |")
    lines += ['', '## MCQ overall accuracy', '', '| Dataset | Row | Paper | Observed | Delta |', '|---|---|---:|---:|---:|']
    for r in records:
        if r['table'] == 'crop-ablation' and r['metric'] == 'uniform':
            lines.append(f"| {r['dataset']} | {r['method']} | {r['paper']:.1f} | {r['observed']:.4f} | {r['delta_pp']:+.4f} |")
    lines += ['', '## MCQ adjacent-row confidence intervals', '', '| Dataset | Change | Paper delta [95% CI] | Observed delta [95% CI] |', '|---|---|---|---|']
    for ds, change, expected, row in ci_display:
        lines.append(f"| {ds} | {change} | {expected[0]} [{expected[1]}, {expected[2]}] | {float(row['delta_pp']):+.4f} [{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}] |")
    lines += ['', '## Retrieval ablation', '', '| Dataset | Method | Metric | Paper | Observed | Delta |', '|---|---|---|---:|---:|---:|']
    for r in records:
        if r['table'] == 'retrieval-decomposition':
            lines.append(f"| {r['dataset']} | {r['method']} | {r['metric']} | {r['paper']} | {r['observed']:.4f} | {r['delta_pp']:+.4f} |")
    lines += ['', '## Interpretation and limits', '',
              '- All six decomposer systems have 400 structural examples; five systems have 344 eligible annotations for each span field. DeBERTa intentionally has no denied-object predictions.',
              '- Half-decimal rounding is handled explicitly (95.25 may be printed as 95.2 by half-even formatting, while a manuscript may use 95.3). Consult the decomposer rows above for any remaining span-metric differences.',
              '- The VOC MCQ C0→C point estimate changes sign, but both the manuscript and reproduced confidence intervals contain zero. This is not evidence that the correction reliably harms VOC accuracy.',
              '- The aligned D/E ablation endpoints use the main-table scorer. Earlier manuscript versions mixed independent-NAES values across these tables; the reconciliation audit documents their verified replacement.',
              '- LAION ablations are additional checks: the two main ablation tables being compared report OpenAI only. LAION outputs should not be compared against those OpenAI values.',
              '- Retrieval-uncertainty comparisons use saved raw-one and uncorrected affirmative-two ranks, not the final corrected pipeline. Bootstrap resampling here performs no model inference.',
              '- Full cell-level values, including every compared CI endpoint, are in comparison.csv. Other appendix tables and the source of the remaining discrepancies are not certified by this comparison.', '']
    (out / 'comparison.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:13]))
    print(f'\nReport: {out / "comparison.md"}')


if __name__ == '__main__':
    main()
