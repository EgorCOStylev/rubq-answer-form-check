"""Verify relocated evaluation sources and legacy imports without writing results."""
import os
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('metrics', 'main_results', 'analyze_nli', 'sp_metrics', 'stability_k9')


def test_evaluation_sources_and_flat_imports(tmp_path):
    mapping = artifact_paths.load_relocations(ROOT)
    stage = tmp_path / 'stage'
    stage.mkdir()
    artifact_paths.stage_sources(ROOT, stage)
    for name in NAMES:
        original = 'src/' + name + '.py'
        assert mapping[original] == 'src/rubq_answer_form_check/evaluation/' + name + '.py'
        assert not (ROOT / original).exists()
        assert artifact_paths.sha256(stage / (name + '.py')) == artifact_paths.SOURCE_HASHES[original]
    probe = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import metrics, main_results, analyze_nli, sp_metrics, stability_k9
for module in (metrics, main_results, analyze_nli, sp_metrics, stability_k9):
    assert Path(module.__file__).resolve().parent == Path(sys.argv[1])
assert metrics.group_sc(['a', 'a', 'b'], 'entity', lambda a,b,k:a==b) == 2/3
assert sp_metrics.group_count(['Москва', 'Москва', 'Париж'], 'entity') == 2
import numpy as np
subsets = stability_k9.subsets_k(2, k=9, n_subsets=3)
assert len(subsets) == 3
assert all(s.shape == (2, 9) and np.all(np.diff(s, axis=1)>0) for s in subsets)
assert all(np.array_equal(a,b) for a,b in zip(subsets, stability_k9.subsets_k(2,k=9,n_subsets=3)))
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
'''
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, '-I', '-c', probe, str(stage)], cwd=tmp_path,
                   env=env, check=True)
