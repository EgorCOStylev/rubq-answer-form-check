"""Verify parameter and data source moves without regenerating frozen subsets."""
import os
from pathlib import Path
import subprocess
import sys

from rubq_answer_form_check.pipeline import artifact_paths

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    'main_params': 'configs',
    'sp_common': 'shared',
    'step1_data': 'data_preparation',
    'freeze_subsets': 'data_preparation',
}

PROBE = '''import sys
import json
from pathlib import Path
stage = Path(sys.argv[1])
sys.path.insert(0, str(stage))
import main_params, sp_common, step1_data, freeze_subsets
for module in (main_params, sp_common, step1_data, freeze_subsets):
    assert Path(module.__file__).resolve().parent == stage
assert main_params.MARGIN == 0.03
assert main_params.BOOT_B == 10000 and main_params.BOOT_SEED == 20261006
assert main_params.N_SAMPLES == sp_common.N_SAMPLES == 10
assert sp_common.CONFIGS['B'] == dict(temperature=0.7, top_k=0, top_p=0.95)
assert sp_common.BASE_SEED == 42 and sp_common.MAX_NEW_TOKENS == 16
assert step1_data.answer_type({'type': 'uri'}) == 'entity'
assert step1_data.answer_type({'type': 'literal', 'datatype': step1_data.DT + 'integer'}) == 'number'
assert freeze_subsets.SEEDS == {'manual_check': 20261115, 'threshold_split': 20261116, 'config_a_check': 20261117}
assert not Path('data').exists()
synthetic = Path('synthetic_rubq.json')
synthetic.write_text(json.dumps([{'uid': 1, 'question_text': 'Example'}]))
assert sp_common.load_rubq(str(synthetic))[1]['uid'] == 1
assert sp_common.load_jsonl('missing.jsonl') == []
assert not Path('data').exists()
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
'''


def test_parameters_and_data_relocations(tmp_path):
    mapping = artifact_paths.load_relocations(ROOT)
    stage = tmp_path / 'stage'
    stage.mkdir()
    artifact_paths.stage_sources(ROOT, stage)
    for name, folder in MODULES.items():
        original = 'src/' + name + '.py'
        assert mapping[original] == 'src/rubq_answer_form_check/' + folder + '/' + name + '.py'
        assert not (ROOT / original).exists()
        assert artifact_paths.sha256(stage / (name + '.py')) == artifact_paths.SOURCE_HASHES[original]
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    subprocess.run([sys.executable, '-I', '-c', PROBE, str(stage)], cwd=tmp_path,
                   env=env, check=True)


def test_main_params_direct_package_import():
    from rubq_answer_form_check.configs import main_params
    assert main_params.MARGIN == 0.03
    assert main_params.CV_FOLDS == 5
