"""Compute FRESH Table 5 (tab:decomposer-quality): decomposer performance on
the 400 hand-annotated gold captions, comparing NegSplit (scratch + BERT-tiny)
against a frozen lexical parser, a count-trained HMM/Viterbi baseline, a
spaCy transformer dependency+cue wrapper, and a DeBERTa+rules cascade.

This performs every system's inference fresh against negsplit/annotation/
annotate_me.csv (400 rows: 60 COCO-MCQ, 40 VOC-MCQ, 60 COCO retrieval, 60
MSR-VTT retrieval, 60 VALSE, 120 NegRefCOCOg) -- the HMM is trained fresh from
the balanced synthetic training CSV, the spaCy wrapper runs
en_core_web_trf fresh, the DeBERTa cascade and both NegSplit checkpoints run
fresh inference -- with NO comparison/assertion against any old cached
"expected" array. Metrics (route accuracy, route macro-F1, negated-span
F1/EM, denied-object F1/EM) are computed directly from each system's fresh
predictions against the gold spans.

Usage:
  python compute_table5_decomposer_quality.py --device cuda \
      --out-dir outputs/table5_decomposer_quality

New external paths needed (not copied into this package):
  - DeBERTa cascade checkpoint: data_pipeline_v2/checkpoints/deberta-decomposer-v2
    (~3.5 GB, on this cluster at
    /cluster/medbow/home/apokhrel/Desktop/negation-retrieval/data_pipeline_v2/checkpoints/deberta-decomposer-v2)
  - HMM training CSV: negsplit/data_balanced_prefix_v3/train.csv (~33 MB, same
    repo layout as negsplit/checkpoints/ in this package -- not copied in;
    pass --train-csv to point at it)
  - spaCy transformer pipeline `en_core_web_trf` (pip/spacy model download,
    already installed in the shared conda env on this cluster)
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # release_package/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "decomposer"))
sys.path.insert(0, str(ROOT / "negsplit"))
sys.path.insert(0, str(ROOT / "negsplit" / "annotation"))

from negsplit import load_negsplit, parse_captions, affirmed_raw  # noqa: E402
from score_annotations import cascade_predictions, locate  # noqa: E402
from evaluate_decomposer_gold import (  # noqa: E402
    WORD, SCAFFOLD, spans, token_set, route_metrics, regex_parse,
)
from paper_protocol import require_inputs, checkpoint_inputs, file_sha256, runtime_metadata

TOKEN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")
STATES = [('positive', 'O'), ('hybrid', 'O'), ('hybrid', 'N'), ('hybrid', 'D'),
          ('bare', 'O'), ('bare', 'N'), ('bare', 'D')]
INDEX = {s: i for i, s in enumerate(STATES)}
SMOOTH = .1


def train_hmm(train_csv):
    vocab = {'<UNK>': 0}
    emissions = [Counter() for _ in STATES]
    trans = np.zeros((7, 7))
    starts = np.zeros(7)
    ends = np.zeros(7)
    texts = set()
    rows = list(csv.DictReader(Path(train_csv).open()))
    for r in tqdm(rows, desc="HMM: counting train rows"):
        text = r['text']
        texts.add(text)
        ns, ne, os, oe = (int(r[k]) for k in ['neg_s', 'neg_e', 'obj_s', 'obj_e'])
        toks = list(TOKEN.finditer(text))
        states = []
        for tok in toks:
            word = tok.group().lower()
            if word not in vocab:
                vocab[word] = len(vocab)
            tag = 'D' if os >= 0 and tok.start() < oe and tok.end() > os else (
                'N' if ns >= 0 and tok.start() < ne and tok.end() > ns else 'O')
            if r['route'] == 'positive':
                tag = 'O'
            state = INDEX[r['route'], tag]
            states.append(state)
            emissions[state][vocab[word]] += 1
        if states:
            starts[states[0]] += 1
            ends[states[-1]] += 1
            for x, y in zip(states, states[1:]):
                trans[x, y] += 1
    emit = np.full((7, len(vocab)), SMOOTH)
    for i, c in enumerate(emissions):
        for word, count in c.items():
            emit[i, word] += count
    emit = np.log(emit / emit.sum(1, keepdims=True))
    tr = np.full((7, 7), -np.inf)
    end = np.zeros(7)
    for i, state in enumerate(STATES):
        allowed = [j for j, s in enumerate(STATES) if s[0] == state[0]]
        denom = trans[i, allowed].sum() + ends[i] + SMOOTH * (len(allowed) + 1)
        tr[i, allowed] = np.log((trans[i, allowed] + SMOOTH) / denom)
        end[i] = np.log((ends[i] + SMOOTH) / denom)
    start = np.log((starts + SMOOTH) / (starts.sum() + 7 * SMOOTH))
    return (vocab, emit, tr, start, end), texts


def longest(indices):
    if not indices:
        return []
    runs = []
    run = [indices[0]]
    for x in indices[1:]:
        if x == run[-1] + 1:
            run.append(x)
        else:
            runs.append(run)
            run = [x]
    runs.append(run)
    return max(runs, key=len)


def hmm_parse(text, model):
    vocab, emit, tr, start, end = model
    toks = list(TOKEN.finditer(text))
    if not toks:
        return dict(route='positive', negated='', neg_obj='')
    obs = [vocab.get(t.group().lower(), 0) for t in toks]
    values = start + emit[:, obs[0]]
    back = []
    for word in obs[1:]:
        scores = values[:, None] + tr
        which = scores.argmax(0)
        back.append(which)
        values = scores[which, np.arange(7)] + emit[:, word]
    state = int((values + end).argmax())
    path = [state]
    for row in reversed(back):
        state = int(row[state])
        path.append(state)
    path.reverse()
    route = STATES[path[0]][0]

    def get(tags):
        run = longest([i for i, s in enumerate(path) if STATES[s][1] in tags])
        return text[toks[run[0]].start():toks[run[-1]].end()] if run else ''

    return dict(route=route, negated='' if route == 'positive' else (text if route == 'bare' else get({'N', 'D'})),
                neg_obj='' if route == 'positive' else get({'D'}))


def spacy_parse(doc, mod, text):
    cues = mod.find_negation_cues(doc)
    if not cues:
        return dict(route='positive', negated='', neg_obj='')
    cue = cues[0]
    span = None
    for candidate in cues:
        found = mod.clause_char_span(candidate)
        if found is not None:
            cue = candidate
            span = found
            break
    if span is None:
        subtree = list(cue.subtree)
        span = (min(t.idx for t in subtree), max(t.idx + len(t) for t in subtree))
    start, end = span
    rem = text[:start] + ' ' + text[end:]
    informative = [w.lower() for w in WORD.findall(rem) if w.lower() not in SCAFFOLD | {'and', 'or', 'but', 'while', 'as'}]
    subject_first = bool(re.search(r'\b(?:is|are|was|were)\s+not\s+(?:present|visible|shown|included|found|depicted|seen)\b', text, re.I))
    route = 'bare' if subject_first or not informative else 'hybrid'
    if route == 'bare':
        start, end = 0, len(text)
    chunks = [c for c in doc.noun_chunks if c.start_char >= start and c.end_char <= end]
    after = [c for c in chunks if c.end_char > cue.idx + len(cue)]
    chosen = next((c for c in after if c.start <= cue.head.i < c.end), after[0] if after else (chunks[0] if chunks else None))
    if chosen is not None:
        tokens = list(chosen)
        while tokens and (tokens[0].i == cue.i or tokens[0].lower_ in {'no', 'not', 'without', 'neither', 'nor'}):
            tokens.pop(0)
        obj = text[tokens[0].idx:tokens[-1].idx + len(tokens[-1])] if tokens else ''
    else:
        obj = text[cue.idx + len(cue):end].strip(' ,.;:')
    return dict(route=route, negated=text[start:end].strip(' ,.;:'), neg_obj=obj)


def score_system(name, gold, pred, out_dir=None):
    if len(gold) != len(pred):
        raise ValueError(f'{name}: prediction count does not match gold rows')
    records = []
    for r, p in zip(gold.itertuples(), pred):
        ns = spans(r.text, r.negated)
        os_ = spans(r.text, r.neg_obj, within=ns[0] if r.route == 'hybrid' and len(ns) == 1 else None)
        pns = spans(r.text, p.get('negated') or '')
        pns = pns if len(pns) == 1 else []
        pos = spans(r.text, p.get('neg_obj') or '', within=pns[0] if pns else None)
        rec = dict(system=name, id=r.id, gold_route=r.route, pred_route=p['route'])
        for field, gs, ps in [('negated', ns, pns), ('neg_obj', os_, pos)]:
            valid = r.route != 'positive' and len(gs) == 1 and not (field == 'neg_obj' and name == 'deberta_rules_cascade')
            rec[field + '_eligible'] = valid
            if valid:
                a = token_set(r.text, gs[0])
                z = token_set(r.text, ps[0] if len(ps) == 1 else None)
                hit = len(a & z)
                rec[field + '_f1'] = 2 * hit / (len(a) + len(z)) if a or z else 1.
                rec[field + '_em'] = int(a == z)
        records.append(rec)
    frame = pd.DataFrame(records)
    if out_dir:
        frame.to_csv(Path(out_dir) / f'{name}_per_example.csv', index=False)
        (Path(out_dir) / f'{name}_predictions.json').write_text(json.dumps(pred, indent=2))
    acc, mf, _ = route_metrics(frame.gold_route, frame.pred_route)
    row = dict(system=name, n=len(frame), route_accuracy=acc, route_macro_f1=mf)
    for field, label in [('negated', 'negated_span'), ('neg_obj', 'denied_object')]:
        v = frame[frame[field + '_eligible']]
        row[label + '_n'] = len(v)
        row[label + '_f1'] = 100 * v[field + '_f1'].mean() if len(v) else float('nan')
        row[label + '_em'] = 100 * v[field + '_em'].mean() if len(v) else float('nan')
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--gold-csv', default=str(ROOT / 'negsplit' / 'annotation' / 'annotate_me.csv'))
    ap.add_argument('--train-csv', default=None,
                     help='HMM training CSV (not copied into this package; see module docstring)')
    ap.add_argument('--deberta-checkpoint',
                     default=None,
                     help='DeBERTa cascade checkpoint dir (~3.5GB, not copied in)')
    ap.add_argument('--scratch-checkpoint', default=str(ROOT / 'negsplit' / 'checkpoints' / 'negsplit-scratch'))
    ap.add_argument('--berttiny-checkpoint', default=str(ROOT / 'negsplit' / 'checkpoints' / 'negsplit-berttiny'))
    ap.add_argument('--skip-hmm', action='store_true', help='skip the HMM baseline (requires --train-csv)')
    ap.add_argument('--skip-spacy', action='store_true', help='skip the spaCy baseline (requires en_core_web_trf)')
    ap.add_argument('--skip-deberta', action='store_true', help='skip the DeBERTa cascade (requires --deberta-checkpoint)')
    ap.add_argument('--spacy-model', default='en_core_web_trf')
    ap.add_argument('--check-inputs', action='store_true', help='validate prerequisites and exit without inference')
    ap.add_argument('--out-dir', default=str(HERE / 'outputs' / 'table5_decomposer_quality'))
    args = ap.parse_args()
    required = {'gold annotations': args.gold_csv,
                **checkpoint_inputs('scratch', args.scratch_checkpoint),
                **checkpoint_inputs('berttiny', args.berttiny_checkpoint)}
    if not args.skip_hmm:
        required['HMM training CSV (--train-csv)'] = args.train_csv
    if not args.skip_deberta:
        required['DeBERTa checkpoint (--deberta-checkpoint)'] = args.deberta_checkpoint
        if args.deberta_checkpoint:
            required['DeBERTa config'] = Path(args.deberta_checkpoint) / 'config.json'
    require_inputs(required)
    if not args.skip_deberta:
        checkpoint = Path(args.deberta_checkpoint)
        if not any((checkpoint / filename).is_file() for filename in [
            'model.safetensors', 'pytorch_model.bin', 'model.safetensors.index.json',
            'pytorch_model.bin.index.json']):
            raise SystemExit('DeBERTa checkpoint directory has no model weights or shard index')
    gold = pd.read_csv(args.gold_csv, dtype=str).fillna('')
    needed = {'id', 'text', 'route', 'negated', 'neg_obj'}
    if not needed.issubset(gold.columns) or gold.empty:
        raise SystemExit(f'Gold CSV must contain nonempty rows and columns {sorted(needed)}')
    if not gold.route.isin(['positive', 'hybrid', 'bare']).all():
        raise SystemExit('Gold routes must be positive, hybrid, or bare')
    if not args.skip_hmm:
        columns = set(pd.read_csv(args.train_csv, nrows=0).columns)
        if not {'text', 'route', 'neg_s', 'neg_e', 'obj_s', 'obj_e'}.issubset(columns):
            raise SystemExit('HMM CSV lacks required text/route/character-span columns')
    if not args.skip_spacy:
        import importlib.util
        if importlib.util.find_spec(args.spacy_model) is None and not Path(args.spacy_model).exists():
            raise SystemExit(f'spaCy model {args.spacy_model!r} is not installed; install it or explicitly --skip-spacy')
    if args.check_inputs:
        print(f'Prerequisites checked; {len(gold)} gold rows. No inference executed.')
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; run inside a GPU allocation')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (out / 'COMPLETE').unlink(missing_ok=True)
    protocol = dict(gold_rows=len(gold), gold_sha256=file_sha256(args.gold_csv),
                    training_sha256=file_sha256(args.train_csv) if not args.skip_hmm else None,
                    skipped=dict(hmm=args.skip_hmm, spacy=args.skip_spacy, deberta=args.skip_deberta),
                    spacy_model=args.spacy_model, device=args.device,
                    scratch=runtime_metadata(args.scratch_checkpoint),
                    berttiny=runtime_metadata(args.berttiny_checkpoint),
                    population='full supplied gold set; no overlap exclusion (main decomposer table)')
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(f'gold rows: {len(gold)}', flush=True)

    rows = []
    def record(name, predictions):
        rows.append(score_system(name, gold, predictions, out))
        pd.DataFrame(rows).to_csv(out / 'table5_decomposer_quality.csv', index=False)

    print('Lexical parser ...', flush=True)
    pred = [regex_parse(t) for t in tqdm(gold.text, desc='lexical parser')]
    record('lexical_parser', pred)

    if not args.skip_hmm:
        print('HMM count/Viterbi ...', flush=True)
        model, _ = train_hmm(args.train_csv)
        pred = [hmm_parse(t, model) for t in tqdm(gold.text, desc='HMM inference')]
        record('hmm_count_viterbi', pred)

    if not args.skip_spacy:
        print('spaCy transformer wrapper ...', flush=True)
        import importlib.util
        import spacy
        spec = importlib.util.spec_from_file_location('spacy_frozen_module', ROOT / 'decomposer' / 'spacy_decomposer.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        nlp = spacy.load(args.spacy_model, disable=['ner'])
        docs = list(tqdm(nlp.pipe(gold.text.tolist(), batch_size=8), total=len(gold), desc='spaCy parsing'))
        pred = [spacy_parse(doc, mod, text) for doc, text in zip(docs, gold.text)]
        record('spacy_trf_fixed_wrapper', pred)
        del nlp, docs

    if not args.skip_deberta:
        print('DeBERTa + rules cascade ...', flush=True)
        pred = cascade_predictions(gold.text.tolist(), args.deberta_checkpoint, str(ROOT / 'decomposer'), device=args.device)
        record('deberta_rules_cascade', pred)

    for name, ckpt in [('negsplit_scratch', args.scratch_checkpoint), ('negsplit_berttiny', args.berttiny_checkpoint)]:
        print(f'NegSplit ({name}) ...', flush=True)
        model, tok = load_negsplit(ckpt, device=args.device)
        pred = parse_captions(gold.text.tolist(), model, tok, device=args.device)
        record(name, pred)
        del model, tok

    table = pd.DataFrame(rows)
    table.to_csv(out / 'table5_decomposer_quality.csv', index=False)
    print(table.to_string(index=False), flush=True)
    (out / 'COMPLETE').write_text('done\n')


if __name__ == '__main__':
    main()
