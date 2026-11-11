"""Prepare a manuscript patch from verified saved results; never edit the source.

Updates main MCQ, decomposer quality and OpenAI component ablation tables,
plus their directly associated prose. No inference or historical score replay.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import difflib
import hashlib
import json
from pathlib import Path
import re

NUMBER = r'[+-]?\d+\.\d+'


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def fmt(value, sign=False):
    number = Decimal(str(value)).quantize(Decimal('.1'), rounding=ROUND_HALF_UP)
    return format(number, '+.1f' if sign else '.1f')


def numbers(text, values):
    values = iter(values)
    count = len(re.findall(NUMBER, text))
    replacements = list(values)
    if count != len(replacements):
        raise ValueError(f'Expected {count} numeric values, got {len(replacements)} in {text}')
    values = iter(replacements)
    return re.sub(NUMBER, lambda match: next(values), text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manuscript', type=Path, required=True)
    ap.add_argument('--main-results', type=Path, required=True)
    ap.add_argument('--support-results', type=Path, required=True)
    ap.add_argument('--historical-quality-csv', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    original = args.manuscript.read_text()
    updated = original
    quality = rows(args.support_results / 'decomposer_quality/table5_decomposer_quality.csv')
    main_mcq = rows(args.main_results / 'mcq/fresh_table1_table3.csv')
    quality_by_name = {row['system']: row for row in quality}
    history = rows(args.historical_quality_csv)
    evidence = []
    keys = ['route_accuracy', 'route_macro_f1', 'negated_span_f1', 'negated_span_em', 'denied_object_f1', 'denied_object_em']
    historical_keys = ['route_accuracy', 'route_macro_f1', 'negated_raw_macro_token_f1',
                       'negated_raw_token_em', 'neg_obj_macro_token_f1', 'neg_obj_token_em']
    for system, current_tag, old_tag in [('negsplit_scratch', 'scratch-balanced-prefix-v3', 'scratch-v2'),
                                        ('negsplit_berttiny', 'berttiny-balanced-prefix-v3', 'berttiny-pruned-v2')]:
        current = quality_by_name[system]
        matched = next(row for row in history if row['system'] == current_tag and row['population'] == 'all_400')
        legacy = next(row for row in history if row['system'] == old_tag and row['population'] == 'all_400')
        diffs = {key: float(current[key]) - float(matched[old_key]) for key, old_key in zip(keys, historical_keys)}
        if max(abs(delta) for delta in diffs.values()) > 1e-10:
            raise ValueError(f'{system}: fresh metrics do not match historical balanced-checkpoint metrics')
        evidence.append(dict(system=system, balanced_checkpoint=current_tag, legacy_checkpoint=old_tag,
                             fresh_minus_historical_balanced=diffs,
                             historical_legacy_span_values={key: legacy[key] for key in historical_keys[2:]}))

    def table(label, transform):
        nonlocal updated
        start = updated.index('\\label{' + label + '}')
        ending = re.search(r'\\end\{(?:wraptable|table)\}', updated[start:])
        end = start + ending.start()
        updated = updated[:start] + transform(updated[start:end]) + updated[end:]

    quality_names = {'Lexical parser': 'lexical_parser', 'HMM': 'hmm_count_viterbi',
                     'spaCy': 'spacy_trf_fixed_wrapper', 'DeBERTa cascade': 'deberta_rules_cascade',
                     'NegSplit (scratch)': 'negsplit_scratch', 'NegSplit (BERT)': 'negsplit_berttiny'}

    def quality_table(text):
        for display, system in quality_names.items():
            row = quality_by_name[system]
            fields = keys[:4] if system == 'deberta_rules_cascade' else keys
            pattern = re.escape(display) + r'(\s*&[\s\S]*?)\\\\'
            text, count = re.subn(pattern, lambda match: display + numbers(match.group(1), [fmt(row[key]) for key in fields]) + r'\\', text, count=1)
            if count != 1:
                raise ValueError(f'Missing quality row {display}')
        return text
    table('tab:decomposer-quality', quality_table)

    def main_table(text):
        matches = list(re.finditer(r'(& NAES \((independent|conditioned)\) & [^\n]*\n)([\s\S]*?)\\\\', text))
        if len(matches) != 4:
            raise ValueError('Expected two NAES rows per backbone')
        for i, match in reversed(list(enumerate(matches))):
            bb = 'openai' if i < 2 else 'laion'
            mode = match.group(2)
            values = []
            for dataset in ['COCO-MCQ', 'VOC-MCQ']:
                row = next(row for row in main_mcq if row['backbone'] == bb and row['dataset'] == dataset and mode in row['method'])
                values += [fmt(row[key]) for key in ['Pos', 'Neg.-only', 'Hyb', 'Overall']]
            replacement = match.group(1) + numbers(match.group(3), values) + r'\\'
            text = text[:match.start()] + replacement + text[match.end():]
        pattern = r'(&\s*\\multicolumn\{2\}\{l\}\{\\textcolor\{gaintext\}\{\$\\Delta\$ improvement\}\})([\s\S]*?)\\\\'
        matches = list(re.finditer(pattern, text))
        if len(matches) != 2:
            raise ValueError('Expected two main-MCQ gain rows')
        for i, match in reversed(list(enumerate(matches))):
            bb = ['openai', 'laion'][i]
            values = []
            for dataset in ['COCO-MCQ', 'VOC-MCQ']:
                base = next(row for row in main_mcq if row['backbone'] == bb and row['dataset'] == dataset and row['method'].startswith('Plain'))
                full = next(row for row in main_mcq if row['backbone'] == bb and row['dataset'] == dataset and 'conditioned' in row['method'])
                values += [fmt(Decimal(full[key]) - Decimal(base[key]), True) for key in ['Pos', 'Neg.-only', 'Hyb', 'Overall']]
            text = text[:match.start()] + match.group(1) + numbers(match.group(2), values) + r'\\' + text[match.end():]
        return text
    table('tab:mcq', main_table)

    crops, intervals = {}, {}
    import numpy as np
    for dataset in ['coco', 'voc']:
        folder = args.support_results / f'mcq_ablation/openai/scratch/{dataset}'
        crops[dataset] = {row['row'].split('_')[0]: row for row in rows(folder / 'ladder.csv')}
        intervals[dataset] = {row['comparison'].split(' -> ')[1].split('_')[0]: row
                              for row in rows(folder / 'adjacent_deltas.csv') if row['type'] == 'overall'}
        main_saved = np.load(args.main_results / f'mcq/openai/{dataset}/question_accuracy.npz')
        ablation_saved = np.load(folder / 'per_question.npz')
        for row_id, key in [('D', 'independent'), ('E', 'conditioned')]:
            actual_key = next(key for key in ablation_saved.files if key.startswith(row_id + '_'))
            np.testing.assert_array_equal(main_saved[key], ablation_saved[actual_key])
        evidence.append(dict(dataset=dataset, main_ablation_D_E_per_question_exact=True))

    def crop_table(text):
        def replace(match):
            row_id = match.group(1)
            cells = match.group(2).split('&')
            if len(cells) != 13:
                raise ValueError('Unexpected crop-ablation row width')
            for dataset, start in [('coco', 1), ('voc', 7)]:
                row = crops[dataset][row_id]
                for offset, metric in enumerate(['positive', 'hybrid', 'negative', 'uniform']):
                    cell = re.sub(r'\\textbf\{(' + NUMBER + r')\}', r'\1', cells[start + offset])
                    value = fmt(row[metric])
                    if float(row[metric]) == max(float(r[metric]) for r in crops[dataset].values()):
                        value = r'\textbf{' + value + '}'
                    cells[start + offset] = numbers(cell, [value])
                if row_id != 'A':
                    interval = intervals[dataset][row_id]
                    cells[start + 4] = numbers(cells[start + 4], [fmt(interval['delta_pp'], True)])
                    cells[start + 5] = numbers(cells[start + 5], [fmt(interval['ci_low'], True), fmt(interval['ci_high'], True)])
            return row_id + ' &' + '&'.join(cells) + r'\\'
        text, count = re.subn(r'(?:^|(?<=\n))(A|B|C0|C|D|D2|E)\s*&([\s\S]*?)\\\\', replace, text)
        if count != 7:
            raise ValueError(f'Expected seven component rows; found {count}')
        return text
    table('tab:crop-ablation', crop_table)

    def paragraph(prefix, transform):
        nonlocal updated
        start = updated.index(prefix)
        end = updated.index('\n\n', start)
        updated = updated[:start] + transform(updated[start:end]) + updated[end:]

    paragraph(r'\paragraph{Decomposer variants:}', lambda text: text.replace('90.4\\%', '90.6\\%').replace('92.2\\%', '91.9\\%').replace('71.5\\%', '72.7\\%').replace('73.3\\%', '72.6\\%'))
    paragraph(r'\paragraph{MCQ:}', lambda text: text.replace('6.8\\% to 84.5\\%', '6.8\\% to 84.4\\%'))
    paragraph(r'\paragraph{MCQ components:}', lambda text: text.replace('16.3 and 28.6 points', '16.3 and 28.7 points'))
    paragraph('Candidate conditioning provides further improvement.', lambda text: text.replace('7.3 on VOC', '7.2 on VOC').replace('5.1 and 3.1 points', '5.2 and 3.2 points'))
    paragraph(r'\paragraph{Contribution of candidate context:}', lambda text: text.replace('74.6\\% and 81.4\\%', '74.6\\% and 81.3\\%'))
    # Clarify provenance without changing the evaluation population.
    phrase = 'green denied-object extraction. Bold indicates metric-wise best.'
    if phrase not in updated:
        raise ValueError('Expected decomposer caption provenance insertion point')
    updated = updated.replace(phrase, 'green denied-object extraction. Both NegSplit rows use the balanced checkpoints evaluated downstream. Bold indicates metric-wise best.', 1)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    revised = out / 'paper_7.reconciled.tex'
    revised.write_text(updated)
    relative = 'Training-free Negation Awareness/paper_7.tex'
    patch = ''.join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                       fromfile='"a/' + relative + '"', tofile='"b/' + relative + '"'))
    (out / 'paper_7.patch').write_text(patch)
    (out / 'audit.json').write_text(json.dumps(dict(
        original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        revised_sha256=hashlib.sha256(updated.encode()).hexdigest(), evidence=evidence,
        scope='main MCQ + full-400 decomposer quality + OpenAI component table and directly associated prose',
        untouched='retrieval results; other appendix evaluations; model code and predictions'), indent=2))
    print(f'Prepared {revised} and {out / "paper_7.patch"}; original manuscript unchanged.')


if __name__ == '__main__':
    main()
