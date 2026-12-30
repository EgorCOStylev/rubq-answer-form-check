import importlib.util
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

spec = importlib.util.spec_from_file_location('replay_v2', Path(__file__).resolve().parents[1] / 'src/replay_v2.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class ReplayChecks(unittest.TestCase):
    def test_output_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            with self.assertRaises(ValueError):
                replay.validate_output(root / 'results', root)
            with self.assertRaises(FileExistsError):
                replay.validate_output(Path(tmp), root)
            self.assertEqual(replay.validate_output(Path(tmp) / 'new', root), Path(tmp) / 'new')

    def test_comparison_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            a.mkdir(); b.mkdir()
            for name in replay.OUTPUTS:
                (a / name).write_bytes(b'{}')
                (b / name).write_bytes(b'{}')
            self.assertTrue(replay.compare_outputs(a, b)['exact_match'])
            (b / replay.OUTPUTS[0]).write_bytes(b'{ }')
            self.assertFalse(replay.compare_outputs(a, b)['exact_match'])

    def test_bad_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'file'
            p.write_bytes(b'input')
            replay.require_hash(p, replay.sha256(p))
            with self.assertRaises(ValueError):
                replay.require_hash(p, '0' * 64)
