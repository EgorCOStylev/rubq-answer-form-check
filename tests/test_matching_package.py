"""Matching migration contracts: package APIs and legacy source isolation."""
import os
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths

ROOT = Path(__file__).resolve().parents[1]


def test_matching_package_imports(tmp_path):
    probe = """import sys
from pathlib import Path
from rubq_answer_form_check.matching import match, match_192
assert match_192.correct_v2('Москва', ['Москва'], 'entity')
assert Path(match.__file__).parent.name == 'matching'
assert Path(match_192.__file__).parent.name == 'matching'
assert 'match' not in sys.modules
"""
    subprocess.run([sys.executable, '-c', probe], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')), check=True)


def test_legacy_matching_uses_verified_staging():
    import match, match_robust, main_signals
    locations = {Path(m.__file__).resolve().parent for m in (match, match_robust, main_signals)}
    assert len(locations) == 1
    assert ROOT not in next(iter(locations)).parents
    for module in (match, match_robust, main_signals):
        assert artifact_paths.sha256(module.__file__) == artifact_paths.SOURCE_HASHES['src/' + Path(module.__file__).name]
