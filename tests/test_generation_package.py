"""Generation relocation contracts without loading model weights."""
import os
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths, run_gpu

ROOT = Path(__file__).resolve().parents[1]


def test_generation_helper_package_import(tmp_path):
    probe = '''import sys
from rubq_answer_form_check.generation import gen_utils
assert gen_utils.split_at_eos([1, 2], [-0.2, -0.3], [2]) == ([1], [-0.2], -0.3, True)
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', probe], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')), check=True)


def test_generation_sources_verified_in_gpu_workspace(tmp_path):
    mapping = artifact_paths.load_relocations(ROOT)
    frozen = run_gpu.verify_repo(ROOT)
    run = tmp_path / 'run'
    run.mkdir()
    pip = b'test\n'
    import hashlib
    run_gpu.prepare(run, ROOT, {'pip_freeze_sha256': hashlib.sha256(pip).hexdigest()}, frozen, pip)
    for name in ('gen_utils.py', 'main_generate.py', 'sp_generate.py'):
        original = 'src/' + name
        assert mapping[original] == 'src/rubq_answer_form_check/generation/' + name
        assert not (ROOT / original).exists()
        assert artifact_paths.sha256(run / 'src' / name) == artifact_paths.SOURCE_HASHES[original]
