"""Read-only, standard-library audit of local release provisioning."""
import argparse
import csv
import json
import os
from pathlib import Path


def audit(root):
    issues = []
    # Do not follow symlinked directories or inspect generated feature tensors.
    excluded = {'.git', '.codex', '.agents', '.aws', '__pycache__'}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in excluded]
        for name in dirs + files:
            path = Path(directory) / name
            if path.is_symlink():
                target = path.resolve()
                if not target.is_relative_to(root) or not path.exists():
                    issues.append(dict(kind='external_or_broken_symlink',
                                       path=str(path.relative_to(root)), target=str(target)))
    for relative in ['cache/outputs/cc3m_presence_calibration/external_scores.csv',
                     'cache/outputs/laion2b/cc3m_presence_calibration/external_scores.csv']:
        path = root / relative
        if not path.is_file():
            issues.append(dict(kind='missing_calibration_manifest', path=relative))
            continue
        with path.open(newline='') as stream:
            rows = csv.DictReader(stream)
            if 'image_path' not in (rows.fieldnames or []):
                issues.append(dict(kind='missing_image_path_column', path=relative))
                continue
            images = {r['image_path'] for r in rows}
        missing = [p for p in sorted(images) if not Path(p).is_file()]
        issues.append(dict(kind='external_images_inventory', path=relative,
                           images=len(images), missing=len(missing), examples=missing[:5]))
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = dict(scope='Local provisioning only; not proof of clean-install reproducibility',
                  findings=audit(args.root.resolve()))
    encoded = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + '\n')
    print(encoded)


if __name__ == '__main__':
    main()
