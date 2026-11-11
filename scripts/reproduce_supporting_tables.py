"""Prepare/check/run decomposer quality and core MCQ/retrieval ablations.

Run inside a GPU allocation. --check-inputs never performs model inference;
--dry-run only prints commands. Missing prerequisites abort before evaluation.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'pipeline/core/scripts'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scratch-checkpoint', type=Path, required=True)
    ap.add_argument('--berttiny-checkpoint', type=Path)
    ap.add_argument('--train-csv', type=Path, help='balanced NegSplit synthetic training CSV for HMM')
    ap.add_argument('--deberta-checkpoint', type=Path)
    ap.add_argument('--neat-data-dir', type=Path, help='parent of raw_data/images and raw_data/videos')
    ap.add_argument('--stages', default='quality,crop,retrieval')
    ap.add_argument('--backbones', default='openai', help='openai matches main ablation tables; optionally openai,laion')
    ap.add_argument('--decomposers', default='scratch', help='ablation checkpoints: scratch and/or berttiny; quality always evaluates both')
    ap.add_argument('--spacy-model', default='en_core_web_trf')
    ap.add_argument('--skip-hmm', action='store_true')
    ap.add_argument('--skip-spacy', action='store_true')
    ap.add_argument('--skip-deberta', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--bootstrap-draws', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261006)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/reproduction/supporting')
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    stages = [x.strip() for x in args.stages.split(',') if x.strip()]
    backbones = [x.strip() for x in args.backbones.split(',') if x.strip()]
    tags = [x.strip() for x in args.decomposers.split(',') if x.strip()]
    for name, requested, allowed in [('stages', stages, {'quality', 'crop', 'retrieval'}),
                                      ('backbones', backbones, {'openai', 'laion'}),
                                      ('decomposers', tags, {'scratch', 'berttiny'})]:
        if not requested or set(requested) - allowed:
            ap.error(f'--{name} must be a comma-separated subset of {sorted(allowed)}')
    if ('quality' in stages or 'berttiny' in tags) and args.berttiny_checkpoint is None:
        ap.error('--berttiny-checkpoint is required for quality or BERT-tiny ablations')
    if 'quality' in stages:
        if not args.skip_hmm and args.train_csv is None:
            ap.error('quality requires --train-csv unless explicitly --skip-hmm')
        if not args.skip_deberta and args.deberta_checkpoint is None:
            ap.error('quality requires --deberta-checkpoint unless explicitly --skip-deberta')
    if args.bootstrap_draws < 1 or args.workers < 0:
        ap.error('bootstrap draws must be positive; workers must be nonnegative')
    args.out_dir = args.out_dir.resolve()
    env = os.environ.copy()
    if args.neat_data_dir:
        env['NEAT_DATA_DIR'] = str(args.neat_data_dir.resolve())
    commands = []

    def command(name, filename, extra):
        commands.append((name, [sys.executable, '-u', str(SCRIPTS / filename), *map(str, extra)]))

    if 'quality' in stages:
        extra = ['--scratch-checkpoint', args.scratch_checkpoint.resolve(),
                 '--berttiny-checkpoint', args.berttiny_checkpoint.resolve(),
                 '--spacy-model', args.spacy_model, '--device', 'cuda',
                 '--out-dir', args.out_dir / 'decomposer_quality']
        for option in ['train_csv', 'deberta_checkpoint']:
            if getattr(args, option):
                extra += ['--' + option.replace('_', '-'), getattr(args, option).resolve()]
        for option in ['skip_hmm', 'skip_spacy', 'skip_deberta']:
            if getattr(args, option):
                extra += ['--' + option.replace('_', '-')]
        command('decomposer_quality', 'compute_table5_decomposer_quality.py', extra)
    for backbone in backbones:
        for tag in tags:
            checkpoint = (args.scratch_checkpoint if tag == 'scratch' else args.berttiny_checkpoint).resolve()
            common = ['--checkpoint', checkpoint, '--backbone', backbone, '--device', 'cuda',
                      '--bootstrap-draws', args.bootstrap_draws, '--seed', args.seed]
            if 'crop' in stages:
                for dataset in ['coco', 'voc']:
                    command(f'mcq_ablation_{backbone}_{tag}_{dataset}', 'item1_crop_ablation.py',
                            [*common, '--dataset', dataset, '--tag', tag, '--workers', args.workers,
                             '--out-dir', args.out_dir / f'mcq_ablation/{backbone}/{tag}/{dataset}'])
            if 'retrieval' in stages:
                command(f'retrieval_ablation_{backbone}_{tag}', 'compute_table6_retrieval_decomposition.py',
                        [*common, '--datasets', 'coco,msrvtt',
                         '--out-dir', args.out_dir / f'retrieval_ablation/{backbone}/{tag}'])
    for name, cmd in commands:
        print(f'[{name}] {shlex.join(cmd)}', flush=True)
    if args.dry_run:
        return
    # Preflight every selected entry point before any model inference starts.
    for name, cmd in commands:
        print(f'\nChecking {name}', flush=True)
        subprocess.run([*cmd, '--check-inputs'], cwd=ROOT, env=env, check=True)
    if args.check_inputs:
        print('\nAll selected prerequisite checks passed. No inference executed.', flush=True)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'COMPLETE').unlink(missing_ok=True)
    manifest = dict(commands=[dict(name=name, argv=cmd) for name, cmd in commands],
                    stages=stages, backbones=backbones, ablation_decomposers=tags,
                    skipped_quality_baselines=dict(hmm=args.skip_hmm, spacy=args.skip_spacy, deberta=args.skip_deberta),
                    neat_data_dir=env.get('NEAT_DATA_DIR'), bootstrap_draws=args.bootstrap_draws)
    (args.out_dir / 'commands.json').write_text(json.dumps(manifest, indent=2))
    logs = args.out_dir / 'logs'
    logs.mkdir(exist_ok=True)
    for name, cmd in commands:
        print(f'\nRunning {name}', flush=True)
        with (logs / f'{name}.log').open('w') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        if status:
            raise SystemExit(f'{name} exited with status {status}; see {logs / (name + ".log")}')
    (args.out_dir / 'COMPLETE').write_text('All selected supporting evaluations completed. Compare outputs with the manuscript.\n')


if __name__ == '__main__':
    main()
