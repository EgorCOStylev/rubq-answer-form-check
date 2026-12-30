"""Stage frozen sources for legacy research tests without changing imports."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rubq_answer_form_check.pipeline.artifact_paths import stage_sources


def pytest_configure(config):
    temp = tempfile.TemporaryDirectory(prefix="rubq-test-src-")
    config.add_cleanup(temp.cleanup)
    stage_sources(ROOT, Path(temp.name))
    sys.path.insert(0, temp.name)
    config.add_cleanup(lambda: sys.path.remove(temp.name))
