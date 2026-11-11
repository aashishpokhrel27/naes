"""Prepare/check/run encoder transfer and hardware-specific latency sequentially.

--dry-run prints commands. --check-inputs performs no inference or timing.
--resume reuses matching completed transfer stages; latency is always measured
again when selected because hardware/workload conditions may have changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'pipeline/core/scripts'
PAPER_VARIANTS = ['siglip_vitb16', 'siglip2_vitb32', 'siglip2_vitl16',
                  'vith14_laion2b', 'vitl14_openai', 'vitl14_laion2b']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--tag', choices=['scratch', 'berttiny'], default='scratch')
    ap.add_argument('--stages', default='transfer,latency')
    ap.add_argument('--variants', default=','.join(PAPER_VARIANTS))
    ap.add_argument('--latency-backbones', default='openai')
    ap.add_argument('--neat-data-dir', type=Path)
    ap.add_argument('--external-csv', type=Path, default=ROOT / 'cache/outputs/cc3m_presence_calibration/external_scores.csv')
    ap.add_argument('--mcq-reference-root', type=Path, default=ROOT / 'outputs/reproduction/supporting/mcq_ablation')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/reproduction/transfer_latency')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--image-batch-size', type=int, default=8)
    ap.add_argument('--view-batch-size', type=int, default=32)
    ap.add_argument('--gallery-batch-size', type=int, default=16)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20261027)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    stages = [x.strip() for x in args.stages.split(',') if x.strip()]
    variants = [x.strip() for x in args.variants.split(',') if x.strip()]
    backbones = [x.strip() for x in args.latency_backbones.split(',') if x.strip()]
    if not stages or set(stages) - {'transfer', 'latency'}:
        ap.error('stages must contain transfer and/or latency')
    if not variants or set(variants) - set(PAPER_VARIANTS):
        ap.error(f'variants must be selected from {PAPER_VARIANTS}')
    if not backbones or set(backbones) - {'openai', 'laion'}:
        ap.error('latency backbones must be openai and/or laion')
    if min(args.image_batch_size, args.view_batch_size, args.gallery_batch_size, args.n, args.repeats) < 1 or args.workers < 0:
        ap.error('batch sizes/n/repeats must be positive; workers must be nonnegative')
    args.checkpoint = args.checkpoint.resolve()
    args.out_dir = args.out_dir.resolve()
    env = os.environ.copy()
    if args.neat_data_dir:
        env['NEAT_DATA_DIR'] = str(args.neat_data_dir.resolve())
    commands = []

    def add(name, script, arguments, folder, marker, protocol):
        commands.append(dict(name=name, argv=[sys.executable, '-u', str(SCRIPTS / script), *map(str, arguments)],
                             folder=str(folder), marker=marker, protocol=protocol))

    if 'transfer' in stages:
        transfer_root = args.out_dir / 'backbone_transfer'
        for variant in variants:
            common = ['--checkpoint', args.checkpoint, '--variant', variant, '--device', 'cuda', '--output-root', transfer_root]
            folder = transfer_root / variant
            add(f'{variant}_mcq', 'backbone_transfer_mcq.py',
                [*common, '--external-csv', args.external_csv.resolve(), '--workers', args.workers,
                 '--image-batch-size', args.image_batch_size, '--view-batch-size', args.view_batch_size],
                folder, 'MCQ_COMPLETE', 'mcq_protocol.json')
            add(f'{variant}_retrieval', 'backbone_transfer_retrieval.py',
                [*common, '--datasets', 'coco,msrvtt', '--batch-size', args.gallery_batch_size],
                folder, 'RETRIEVAL_COMPLETE', 'retrieval_protocol.json')
    if 'latency' in stages:
        for backbone in backbones:
            folder = args.out_dir / 'latency' / backbone
            add(f'latency_{backbone}', 'latency_benchmark.py',
                ['--checkpoint', args.checkpoint, '--backbone', backbone, '--device', 'cuda',
                 '--mcq-reference-dir', args.mcq_reference_root.resolve() / backbone / args.tag,
                 '--n', args.n, '--repeats', args.repeats, '--seed', args.seed,
                 '--workers', args.workers, '--out-dir', folder], folder, 'COMPLETE', 'PROTOCOL.json')
    for command in commands:
        print(f"[{command['name']}] {shlex.join(command['argv'])}", flush=True)
    if args.dry_run:
        return
    for command in commands:
        print(f"\nChecking {command['name']}", flush=True)
        subprocess.run([*command['argv'], '--check-inputs'], cwd=ROOT, env=env, check=True)
    if args.check_inputs:
        print('All selected prerequisite checks passed; no experiment executed.', flush=True)
        return
    weight_hash = hashlib.sha256((args.checkpoint / 'negsplit.pt').read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'commands.json').write_text(json.dumps(dict(commands=commands, stages=stages,
        checkpoint_sha256=weight_hash, latency_match_required=False), indent=2))
    logs = args.out_dir / 'logs'
    logs.mkdir(exist_ok=True)
    for command in commands:
        folder = Path(command['folder'])
        if args.resume and not command['name'].startswith('latency') and (folder / command['marker']).is_file():
            protocol_file = folder / command['protocol']
            metadata = json.loads(protocol_file.read_text()) if protocol_file.is_file() else {}
            saved_hash = metadata.get('environment', {}).get('checkpoint_sha256', {}).get('negsplit.pt')
            inputs_match = saved_hash == weight_hash
            if command['name'].endswith('_mcq'):
                inputs_match &= metadata.get('external_sha256') == hashlib.sha256(args.external_csv.read_bytes()).hexdigest()
                inputs_match &= metadata.get('image_batch_size') == args.image_batch_size
                inputs_match &= metadata.get('view_batch_size') == args.view_batch_size
            else:
                cal = folder / 'calibration.json'
                inputs_match &= cal.is_file() and metadata.get('calibration_sha256') == hashlib.sha256(cal.read_bytes()).hexdigest()
                inputs_match &= metadata.get('gallery_batch_size') == args.gallery_batch_size
            if inputs_match:
                print(f"Skipping matching completed transfer stage: {command['name']}", flush=True)
                continue
            raise SystemExit(f"{command['name']}: completion provenance differs; choose a fresh --out-dir")
        print(f"\nRunning {command['name']}", flush=True)
        with (logs / f"{command['name']}.log").open('w') as log:
            process = subprocess.Popen(command['argv'], cwd=ROOT, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        if status:
            raise SystemExit(f"{command['name']} failed with status {status}; see {log.name}")
    print('All selected stages completed. Compare transfer accuracy; treat latency as hardware-specific measurements.', flush=True)


if __name__ == '__main__':
    main()
