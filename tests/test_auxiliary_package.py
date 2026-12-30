"""Verify final frozen source relocation without executing historical writers."""
import ast
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'check_calculator': 'generation', 'sp_check_eos': 'generation',
    'main_check': 'evaluation', 'main_checks': 'evaluation',
    'manual_check_table': 'matching', 'manual_check_table_192': 'matching',
    'sp_select': 'data_preparation',
}


def test_final_relocations(tmp_path):
    mapping = artifact_paths.load_relocations(ROOT)
    assert set(mapping) & set(artifact_paths.SOURCE_HASHES) == set(artifact_paths.SOURCE_HASHES)
    stage = tmp_path / 'stage'
    stage.mkdir()
    artifact_paths.stage_sources(ROOT, stage)
    for name, folder in MODULES.items():
        original = 'src/' + name + '.py'
        assert mapping[original] == 'src/rubq_answer_form_check/' + folder + '/' + name + '.py'
        assert not (ROOT / original).exists()
        source = stage / (name + '.py')
        assert artifact_paths.sha256(source) == artifact_paths.SOURCE_HASHES[original]
        ast.parse(source.read_bytes(), filename=name + '.py')


def test_auxiliary_read_only_probe(tmp_path):
    stage = tmp_path / 'stage'
    stage.mkdir()
    artifact_paths.stage_sources(ROOT, stage)
    probe = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import main_checks
assert Path(main_checks.__file__).resolve().parent == Path(sys.argv[1])
rows = [{'uid': 1, 'samples': ['a', 'a']}]
nli = {1: {'texts': ['a'], 'M': [[0]]}}
out = main_checks.semantic_entropy_check(rows, nli)
assert out['questions'] == out['se_finite'] == out['se_zero'] == 1
assert 'sp_select' not in sys.modules
assert not Path('data').exists() and not Path('results').exists()
'''
    subprocess.run([sys.executable, '-I', '-c', probe, str(stage)], cwd=tmp_path, check=True)
