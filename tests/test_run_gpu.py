"""CPU-only guard and orchestration tests. No weights or GPU dependencies."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rubq_answer_form_check.pipeline import run_gpu as gpu


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def generation(uid):
    return dict(uid=uid, question=f"q{uid}", prompt="prompt", cfg="B",
                seed=4200000 + uid, gen_sample=gpu.SAMPLE, greedy="a", samples=["a"] * 10,
                t_sec=1.0, greedy_ids=[1], greedy_logprobs=[-0.1], greedy_ntok=1,
                greedy_eos_logprob=-0.2, greedy_stopped_by_eos=True,
                samples_ids=[[1]] * 10, samples_logprobs=[[-0.1]] * 10, samples_ntok=[1] * 10,
                samples_eos_logprob=[-0.2] * 10, samples_stopped_by_eos=[True] * 10)


def nli(uid):
    return dict(uid=uid, variant="qa", texts=["a"], M=[[0]])


def test_frozen_sources():
    assert len(gpu.verify_repo(gpu.REPO)) == 78


def test_external_path(tmp_path):
    repo = tmp_path / "repo"
    dataset = tmp_path / "rubq" / "data.json"
    repo.mkdir()
    dataset.parent.mkdir()
    (dataset.parent / ".git").mkdir()
    for invalid in [repo, repo / "out", tmp_path, dataset, dataset.parent / "out"]:
        with pytest.raises(gpu.RunError, match="overlap|inside"):
            gpu.external_path(invalid, repo, dataset)
    assert gpu.external_path(tmp_path / "out", repo, dataset) == tmp_path / "out"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU workflow")
def test_symlink_and_hardlink_rejected(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    official = tmp_path / "official"
    official.write_text("protected")
    path = run / "output"
    path.symlink_to(official)
    with pytest.raises(gpu.RunError, match="Symlink"):
        gpu.safe_tree(run)
    path.unlink()
    os.link(official, path)
    with pytest.raises(gpu.RunError, match="Unsafe file"):
        gpu.safe_tree(run)
    assert official.read_text() == "protected"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU workflow")
def test_concurrent_run_rejected(tmp_path):
    with gpu.run_lock(tmp_path):
        with pytest.raises(gpu.RunError, match="Another GPU CLI"):
            with gpu.run_lock(tmp_path):
                pytest.fail("Second process got lock")
    with gpu.run_lock(tmp_path):
        pass


def test_no_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(gpu.RunError, match="CUDA unavailable"):
        gpu.environment()


@pytest.mark.parametrize("records", [[{"uid": 0}, {"uid": 0}], [{"uid": 3}], [{"uid": True}]])
def test_bad_uid(records):
    with pytest.raises(gpu.RunError, match="Invalid or duplicate UID"):
        gpu.index(records, {0: "q0", 1: "q1"})


def test_schema_and_truncated_jsonl(tmp_path):
    g, n = tmp_path / "g.jsonl", tmp_path / "n.jsonl"
    append(g, generation(0))
    append(n, nli(0))
    assert set(gpu.validate(g, n, {0: "q0"})[0]) == {0}
    bad = generation(0)
    bad["greedy_logprobs"] = [float("nan")]
    g.unlink()
    append(g, bad)
    with pytest.raises(gpu.RunError, match="Token/logprob"):
        gpu.validate(g, n, {0: "q0"})
    g.write_text('{"uid":0}')
    with pytest.raises(gpu.RunError, match="Truncated JSONL"):
        gpu.rows(g)


def test_checkpoint_prefix(tmp_path):
    paths = gpu.artifact_paths(tmp_path, 5)
    paths["generation"].parent.mkdir(parents=True)
    paths["nli"].parent.mkdir()
    append(paths["generation"], generation(0))
    gpu.checkpoint(tmp_path, paths, "generation", "running")
    old = gpu.read_json(tmp_path / "status.json")
    append(paths["generation"], generation(1))
    gpu.verify_checkpoint(paths, old)
    append(paths["nli"], nli(0))
    with pytest.raises(gpu.RunError, match="outside active stage"):
        gpu.verify_checkpoint(paths, old)
    paths["nli"].unlink()
    paths["generation"].write_text("altered\n" * 1000)
    with pytest.raises(gpu.RunError, match="prefix changed"):
        gpu.verify_checkpoint(paths, old)


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    dataset = tmp_path / "rubq.json"
    dataset.write_text(json.dumps([dict(uid=i, question_text=f"q{i}", answers=[1]) for i in range(1920)]))
    monkeypatch.setattr(gpu, "RUBQ_HASH", gpu.sha(dataset))
    monkeypatch.setattr(gpu, "environment", lambda: {"gpu": "test"})
    args = argparse.Namespace(rubq_json=dataset, output=tmp_path / "run", cache_dir=None,
                              limit=5, generation_seconds=0, nli_seconds=0)
    calls = []

    def launch(run, stage, budget, limit, dataset, paths, cache, lock_fd):
        calls.append(stage)
        seen = gpu.index(gpu.rows(paths[stage]), range(limit))
        todo = [uid for uid in range(limit) if uid not in seen]
        if budget == 0:
            return 2
        for uid in todo[:1] if budget == 1 else todo:
            append(paths[stage], generation(uid) if stage == "generation" else nli(uid))
        return 2 if budget == 1 and len(todo) > 1 else 0

    monkeypatch.setattr(gpu, "launch", launch)
    return args, calls


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU workflow")
def test_orchestration_partial_resume_and_noop(fake_run):
    args, calls = fake_run
    assert gpu.execute(args) == 2
    assert calls == ["generation"]
    args.generation_seconds = 1
    assert gpu.execute(args) == 2
    paths = gpu.artifact_paths(args.output, 5)
    prefix = paths["generation"].read_bytes()
    args.generation_seconds = 100
    args.nli_seconds = 1
    assert gpu.execute(args) == 2
    assert paths["generation"].read_bytes().startswith(prefix)
    prefix_nli = paths["nli"].read_bytes()
    args.nli_seconds = 100
    assert gpu.execute(args) == 0
    assert paths["nli"].read_bytes().startswith(prefix_nli)
    before = gpu.signatures(paths)
    assert gpu.execute(args) == 0
    assert calls == ["generation", "generation", "generation", "nli", "nli"]
    assert gpu.signatures(paths) == before
    assert gpu.read_json(args.output / "status.json")["state"] == "complete"
    args.limit = 6
    with pytest.raises(gpu.RunError, match="Incompatible resume"):
        gpu.execute(args)
    args.limit = 5
    paths["generation"].write_bytes(paths["generation"].read_bytes() + b"\n")
    with pytest.raises(gpu.RunError, match="outside active stage"):
        gpu.execute(args)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GPU workflow")
def test_damage_and_foreign_directory(fake_run):
    args, calls = fake_run
    assert gpu.execute(args) == 2
    ref = args.output / "data/generations.jsonl"
    ref.write_bytes(ref.read_bytes() + b"\n")
    with pytest.raises(gpu.RunError, match="Hash mismatch"):
        gpu.execute(args)
    args.output = args.output.parent / "foreign"
    args.output.mkdir()
    (args.output / "existing.txt").write_text("keep")
    with pytest.raises(gpu.RunError, match="Existing output without manifest"):
        gpu.execute(args)
    assert (args.output / "existing.txt").read_text() == "keep"
    assert calls == ["generation"]
