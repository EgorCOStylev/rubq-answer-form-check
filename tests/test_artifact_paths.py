"""CPU-only relocation tests; all moves take place in disposable copies."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
from rubq_answer_form_check.pipeline import artifact_paths as paths
from rubq_answer_form_check.pipeline import run_gpu as gpu

ORIGINAL = "src/match.py"
TARGET = "src/rubq_answer_form_check/matching/match.py"


def write_map(repo, entries):
    (repo / paths.RELOCATION_MAP).write_text(json.dumps({"version": 1, "relocations": entries}))


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    shutil.copyfile(ROOT / "tests/frozen_sha256.json", repo / "tests/frozen_sha256.json")
    for name in set(paths.SOURCE_HASHES) | set(paths.DOCUMENT_HASHES):
        src = paths.resolve_artifact(ROOT, name, paths.load_relocations(ROOT))
        dest = repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    write_map(repo, {})
    return repo


def move(repo):
    target = repo / TARGET
    target.parent.mkdir(parents=True, exist_ok=True)
    (repo / ORIGINAL).rename(target)
    write_map(repo, {ORIGINAL: TARGET})
    return target


def test_original_and_registered_relocation(repo, tmp_path):
    assert paths.load_relocations(repo) == {}
    assert len(paths.verified_sources(repo, {})) == 27
    target = move(repo)
    mapping = paths.load_relocations(repo)
    assert paths.resolve_artifact(repo, ORIGINAL, mapping) == target
    stage = tmp_path / "flat"
    stage.mkdir()
    paths.stage_sources(repo, stage)
    assert len(list(stage.iterdir())) == 27
    assert paths.sha256(stage / "match.py") == paths.SOURCE_HASHES[ORIGINAL]
    assert not (repo / ORIGINAL).exists()
    # The legacy flat imports must load the staged files, even after relocation.
    probe = """import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import main_signals, match, match_192, metrics, gen_utils
for name in ('main_signals', 'match', 'match_192', 'metrics', 'gen_utils',
             'main_params', 'sp_common', 'signals', 'nli_core'):
    assert Path(sys.modules[name].__file__).resolve().parent == root, name
"""
    subprocess.run([sys.executable, "-c", probe, str(stage)], cwd=tmp_path, check=True)


@pytest.mark.parametrize("mode,match", [("changed", "Checksum mismatch"),
                                        ("missing", "Missing protected"),
                                        ("duplicate", "Both original"),
                                        ("unregistered", "Missing protected")])
def test_invalid_relocated_file(repo, mode, match):
    target = move(repo)
    if mode == "changed":
        target.write_bytes(b"changed")
    elif mode == "missing":
        target.unlink()
    elif mode == "duplicate":
        shutil.copyfile(target, repo / ORIGINAL)
    else:
        write_map(repo, {})
    with pytest.raises(ValueError, match=match):
        paths.verified_sources(repo, paths.load_relocations(repo))


@pytest.mark.parametrize("target", ["../match.py", "/tmp/match.py", "src//match.py",
                                     "src/rubq_answer_form_check/../match.py",
                                     "src/rubq_answer_form_check/matching/other.py",
                                     "src/match.py", "C:\\match.py"])
def test_invalid_target(repo, target):
    write_map(repo, {ORIGINAL: target})
    with pytest.raises(ValueError, match="Invalid"):
        paths.load_relocations(repo)


def test_non_source_relocation_rejected(repo):
    write_map(repo, {"results/main_v2/h3.json": "src/rubq_answer_form_check/h3.json"})
    with pytest.raises(ValueError, match="not permitted"):
        paths.load_relocations(repo)


def test_duplicate_json_keys(repo):
    (repo / paths.RELOCATION_MAP).write_text('{"version":1,"version":1,"relocations":{}}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        paths.load_relocations(repo)


def test_changed_historical_manifest(repo):
    p = repo / "tests/frozen_sha256.json"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        paths.load_relocations(repo)


def test_missing_map(repo):
    (repo / paths.RELOCATION_MAP).unlink()
    with pytest.raises(FileNotFoundError):
        paths.load_relocations(repo)


def test_symlink_target_rejected(repo, tmp_path):
    target = move(repo)
    external = tmp_path / "external.py"
    target.rename(external)
    try:
        target.symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not available")
    with pytest.raises(ValueError, match="Symlink"):
        paths.load_relocations(repo)


def test_gpu_reads_relocated_source(tmp_path):
    # Exercise the actual GPU preflight and copying, without importing torch.
    repo = tmp_path / "repo"
    frozen = json.loads((ROOT / "tests/frozen_sha256.json").read_text())["sha256"]
    names = set(frozen) | set(paths.SOURCE_HASHES) | set(paths.DOCUMENT_HASHES) | {"tests/frozen_sha256.json", paths.RELOCATION_MAP}
    for name in names:
        dest = repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths.resolve_artifact(ROOT, name, paths.load_relocations(ROOT)), dest)
    target = move(repo)
    assert gpu.verify_repo(repo) == frozen
    run = tmp_path / "run"
    run.mkdir()
    pip = b"test\n"
    config = {"pip_freeze_sha256": hashlib.sha256(pip).hexdigest()}
    gpu.prepare(run, repo, config, frozen, pip)
    assert (run / "src/match.py").read_bytes() == target.read_bytes()
    assert not (repo / ORIGINAL).exists()


@pytest.mark.parametrize("original", sorted(paths.DOCUMENT_HASHES))
def test_document_relocation(repo, tmp_path, original):
    target = paths.DOCUMENT_TARGETS[original]
    (repo / target).parent.mkdir(parents=True, exist_ok=True)
    (repo / original).rename(repo / target)
    write_map(repo, {original: target})
    mapping = paths.load_relocations(repo)
    assert paths.resolve_artifact(repo, original, mapping) == repo / target
    stage = tmp_path / "flat"
    stage.mkdir()
    paths.stage_sources(repo, stage)
    assert {p.name for p in stage.iterdir()} == {Path(p).name for p in paths.SOURCE_HASHES}


@pytest.mark.parametrize("mode,message", [("changed", "Checksum mismatch"),
    ("missing", "Missing protected"), ("duplicate", "Both original"),
    ("unregistered", "Missing protected"), ("wrong_target", "Invalid relocation target")])
def test_invalid_document_relocation(repo, mode, message):
    original = "src/analysis_plan.md"
    target = paths.DOCUMENT_TARGETS[original]
    (repo / target).parent.mkdir(parents=True, exist_ok=True)
    (repo / original).rename(repo / target)
    write_map(repo, {original: target})
    if mode == "changed":
        (repo / target).write_bytes(b"changed")
    elif mode == "missing":
        (repo / target).unlink()
    elif mode == "duplicate":
        shutil.copyfile(repo / target, repo / original)
    elif mode == "unregistered":
        write_map(repo, {})
    else:
        write_map(repo, {original: "docs/research/analysis_plan.md"})
    with pytest.raises(ValueError, match=message):
        paths.load_relocations(repo)


def test_complete_document_inventory():
    mapping = paths.load_relocations(ROOT)
    assert set(mapping) == set(paths.SOURCE_HASHES) | set(paths.DOCUMENT_HASHES)
    assert len(paths.DOCUMENT_HASHES) == 7
    assert {k: mapping[k] for k in paths.DOCUMENT_HASHES} == paths.DOCUMENT_TARGETS
    frozen = json.loads((ROOT / "tests/frozen_sha256.json").read_text())["sha256"]
    for original, digest in paths.DOCUMENT_HASHES.items():
        assert paths.sha256(paths.resolve_artifact(ROOT, original, mapping)) == digest
        if original in frozen:
            assert digest == frozen[original]
