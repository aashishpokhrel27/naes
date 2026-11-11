"""Checksums and path containment protect portable asset installation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from prepare_release_assets import sha256
from setup_release import child, verify


class AssetVerificationTests(unittest.TestCase):
    def test_verify_relocated_images_and_detect_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, images = root / 'bundle', root / 'relocated-images'
            bundle.mkdir(); (images / 'shard').mkdir(parents=True)
            image = images / 'shard/a.jpg'; image.write_bytes(b'exact-image-bytes')
            index = bundle / 'calibration_images.json'
            index.write_text(json.dumps({'images': [{'path': 'shard/a.jpg', 'sha256': sha256(image)}]}))
            (bundle / 'manifest.json').write_text(json.dumps({'format': 1, 'files': [
                {'path': index.name, 'sha256': sha256(index)}]}))
            verify(bundle, images)
            image.write_bytes(b'different-image')
            with self.assertRaisesRegex(ValueError, 'image checksum mismatch'):
                verify(bundle, images)
            index.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Asset checksum mismatch'):
                verify(bundle, images)

    def test_reject_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'root'; root.mkdir()
            for path in ['../outside', '/absolute']:
                with self.assertRaises(ValueError): child(root, path)
            (root / 'link').symlink_to(Path(tmp), target_is_directory=True)
            with self.assertRaises(ValueError): child(root, 'link/outside')


if __name__ == '__main__':
    unittest.main()
