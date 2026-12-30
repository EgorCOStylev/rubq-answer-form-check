"""Package entry points share implementations; no model dependencies required."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["replay_v2", "run_gpu"])
def test_cli_help_equivalence(name, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    old = subprocess.check_output([sys.executable, str(ROOT / "src" / (name + ".py")), "--help"], cwd=tmp_path, env=env, text=True)
    new = subprocess.check_output([sys.executable, "-m", "rubq_answer_form_check.pipeline." + name, "--help"], cwd=tmp_path, env=env, text=True)
    assert old == new
    assert "--rubq-json" in new and "--output" in new


def test_package_import_is_lightweight(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    probe = """import sys
from pathlib import Path
from rubq_answer_form_check.pipeline import artifact_paths, replay_v2, run_gpu
assert replay_v2.REPO == run_gpu.REPO == Path(sys.argv[1])
assert replay_v2.stage_sources is artifact_paths.stage_sources
assert run_gpu.resolve_artifact is artifact_paths.resolve_artifact
assert not {'torch', 'transformers', 'numpy'} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", probe, str(ROOT)], cwd=tmp_path, env=env, check=True)
