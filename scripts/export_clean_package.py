"""Export a source-only copy for a clean-folder test; no Git operations."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ['scripts', 'pipeline', 'retrieval', 'coco_detector_correction',
               'decomposer', 'final_results', 'results', 'negsplit', 'valse_negrefcocog', 'configs', 'docs', 'tests']
FILES = ['README.md', 'requirements.txt', 'requirements-tested.txt', 'reproduction.env.example', '.gitignore']
SUFFIXES = {'.py', '.sh', '.json', '.csv', '.md', '.txt', '.log'}
EXCLUDED = {'__pycache__', 'checkpoints', 'cache', 'outputs', '.git', '.pytest_cache'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    dest = args.dest.resolve()
    if dest.exists():
        raise ValueError(f'Refusing to overwrite {dest}')
    if dest.is_relative_to(ROOT):
        raise ValueError('Use a destination outside the source package')
    sources = [(ROOT / f, Path(f)) for f in FILES]
    for name in DIRECTORIES:
        for p in sorted((ROOT / name).rglob('*')):
            relative = p.relative_to(ROOT)
            if any(part in EXCLUDED for part in relative.parts):
                continue
            if p.is_symlink():
                raise ValueError(f'Unexpected source symlink: {relative}')
            if relative == Path('docs/DEVELOPMENT_NOTES.md') or p.name.startswith('logs_') or (p.suffix == '.log' and relative.parts[:2] != ('results', 'main')):
                continue
            if p.is_file() and p.suffix in SUFFIXES:
                sources.append((p, relative))
    for source, relative in sources:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print(f'Exported {len(sources)} source/data-description files to {dest}')
    print('No weights, generated caches, experiment outputs, Git history or machine configuration copied.')
    print('This is a portability test copy; content anonymity review remains separate.')


if __name__ == '__main__':
    main()
