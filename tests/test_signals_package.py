"""Verify signal relocation without model loading or scientific source edits."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths, run_gpu

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('signals', 'main_signals', 'nli_core', 'run_nli', 'run_sc')


def test_signal_sources_and_flat_imports(tmp_path):
    mapping = artifact_paths.load_relocations(ROOT)
    stage = tmp_path / 'stage'
    stage.mkdir()
    artifact_paths.stage_sources(ROOT, stage)
    for name in NAMES:
        original = 'src/' + name + '.py'
        assert mapping[original] == 'src/rubq_answer_form_check/signals/' + name + '.py'
        assert not (ROOT / original).exists()
        assert artifact_paths.sha256(stage / (name + '.py')) == artifact_paths.SOURCE_HASHES[original]
    probe = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import signals, main_signals, nli_core, run_nli, run_sc
for module in (signals, main_signals, nli_core, run_nli, run_sc):
    assert Path(module.__file__).parent == Path(sys.argv[1])
assert signals.auroc([0, 1], [0, 1]) == 1.0
assert nli_core.unique_texts(['a', 'a', 'b']) == (['a', 'b'], [0, 0, 1])
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
'''
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, '-I', '-c', probe, str(stage)], cwd=tmp_path,
                   env=env, check=True)


def test_gpu_nli_relocated_sources(tmp_path):
    frozen = run_gpu.verify_repo(ROOT)
    run = tmp_path / 'run'
    run.mkdir()
    pip = b'test\n'
    run_gpu.prepare(run, ROOT, {'pip_freeze_sha256': hashlib.sha256(pip).hexdigest()}, frozen, pip)
    for name in ('nli_core.py', 'run_nli.py'):
        assert artifact_paths.sha256(run / 'src' / name) == artifact_paths.SOURCE_HASHES['src/' + name]
