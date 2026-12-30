"""Isolated generation and QA-NLI for the existing RuBQ configuration B.

The inference scripts and prompt are copied unchanged. Linux/Kaggle only.
This produces new inference artifacts, not a replay of published metrics.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from .artifact_paths import RELOCATION_MAP, load_relocations, resolve_artifact

REPO = Path(__file__).resolve().parents[3]
RUBQ_SHA = 'fade3eae6a4807c35b19cfce20dfa805fc8c0cdf'
FROZEN_MANIFEST_HASH = 'a55f6a85384b6561d004057821f06e6f299654ca8e77e991ae3aaf96c53f39a9'
RUBQ_HASH = '63d9e32a1bdefb2de713a9ccf3a0f9f0a4a48f2fdddd35b3908d6846b63dc85b'
MODEL_REVISIONS = {
    'Qwen/Qwen2.5-7B-Instruct': 'a09a35458c702b33eeacc393d103063234e8bc28',
    'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7': 'b5113eb38ab63efdd7f280f8c144ea8b13f978ce',
}
SOURCE_HASHES = {
    'main_generate.py': '0c89755721d2c6bfcd0ee83651d00374903a32db39120811a80835e71ff63c30',
    'run_nli.py': '93202f1363b3e0b39d4df66ea955c4f77c51957a7d0ad385f42d82dfe02b7ea8',
    'sp_common.py': 'ca7a53b288f0490e2072e4a12c0b1402c17248f69ca11376679d0aa1ff192f06',
    'sp_generate.py': '448fc25f3250ac514133435232e1997320ed3506cb1a6fc7271ae60014e5b640',
    'gen_utils.py': 'e766074c80124325930a556922d2f7f4ef6e50fa46f878f604101362b4b951c7',
    'match.py': 'e1364df23d1ceb5d21ed9eca318d652e0ce5a2da40e95aacd96ddc353b473897',
    'nli_core.py': '931df5af7a794aedbf195f23ef8cd7fdb8d64952c1cd7f6dbc5dc69dc0ce712c',
}
PACKAGES = ('torch', 'transformers', 'bitsandbytes', 'accelerate', 'sentencepiece', 'protobuf', 'huggingface_hub', 'pymorphy3', 'pymorphy3-dicts-ru', 'numpy')
ADAPTER = """import os, sys, json, runpy
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
pins=json.loads(os.environ['MODEL_REVISIONS'])
for cls in (AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification):
    original=cls.from_pretrained
    def pinned(model, *args, _original=original, **kwargs):
        if model not in pins: raise RuntimeError('Unapproved model: '+str(model))
        if 'revision' in kwargs and kwargs['revision']!=pins[model]: raise RuntimeError('Revision conflict')
        kwargs['revision']=pins[model]
        print('Pinned model:',model,pins[model],flush=True)
        return _original(model,*args,**kwargs)
    cls.from_pretrained=staticmethod(pinned)
script=sys.argv[1]; sys.argv=sys.argv[1:]
sys.path.insert(0,os.path.dirname(os.path.abspath(script)))
runpy.run_path(script,run_name='__main__')
"""
SAMPLE = dict(max_new_tokens=16, do_sample=True, repetition_penalty=1.0,
              num_return_sequences=10, temperature=0.7, top_k=0, top_p=0.95)


class RunError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RunError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    # Atomic replacement avoids a truncated manifest/status on interruption.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".state-", delete=False) as f:
        temp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def verify_hash(path, digest):
    require(path.is_file() and sha(path) == digest, f"Hash mismatch: {path}")


def external_path(path, repo, dataset):
    path, repo, dataset = (Path(p).resolve() for p in (path, repo, dataset))
    require(path != repo and repo not in path.parents and path not in repo.parents,
            "Output/cache overlaps repository")
    require(path != dataset and path not in dataset.parents,
            "Output/cache overlaps dataset")
    dataset_checkout = next((p for p in dataset.parents if (p / ".git").exists()), None)
    if dataset_checkout is not None:
        require(path != dataset_checkout and dataset_checkout not in path.parents,
                "Output/cache inside dataset checkout")
    return path


def safe_tree(path):
    # All managed mutable paths must be regular files/dirs, not links to inputs.
    for p in path.rglob("*"):
        require(not p.is_symlink(), f"Symlink in run: {p}")
        require(p.is_dir() or (p.is_file() and p.stat().st_nlink == 1),
                f"Unsafe file in run: {p}")


@contextmanager
def run_lock(path):
    import fcntl
    fd = os.open(path / ".run.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        require(os.fstat(fd).st_nlink == 1, "Unsafe lock file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RunError("Another GPU CLI process owns this run") from e
        yield fd
    finally:
        os.close(fd)


def verify_repo(repo):
    verify_hash(repo / "tests/frozen_sha256.json", FROZEN_MANIFEST_HASH)
    frozen = read_json(repo / "tests/frozen_sha256.json")["sha256"]
    relocations = load_relocations(repo)
    for name, digest in frozen.items():
        verify_hash(resolve_artifact(repo, name, relocations), digest)
    for name, digest in SOURCE_HASHES.items():
        verify_hash(resolve_artifact(repo, "src/" + name, relocations), digest)
    return frozen


def expected_questions(dataset, limit):
    verify_hash(dataset, RUBQ_HASH)
    questions = sorted((q for q in read_json(dataset) if q["answers"]), key=lambda q: q["uid"])
    require(len(questions) == 1920 and len({q["uid"] for q in questions}) == 1920,
            "Unexpected RuBQ question count or duplicate UID")
    require(0 <= limit <= 1920, "Limit must be 0 (full) or 1..1920")
    return {q["uid"]: q["question_text"] for q in (questions[:limit] if limit else questions)}


def environment():
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable; enable GPU")
    return dict(python=sys.version, platform=platform.machine(),
                packages={p: md.version(p) for p in PACKAGES},
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                capability=list(torch.cuda.get_device_capability(0)),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)


def checkout_provenance(repo):
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        return dict(repo_head=None, repo_dirty=None)
    return dict(repo_head=head, repo_dirty=dirty)


def prepare(run, repo, config, frozen, pip_freeze):
    manifest = run / "manifest.json"
    if manifest.exists():
        require(read_json(manifest) == config, "Incompatible resume configuration")
    else:
        require({p.name for p in run.iterdir()} <= {".run.lock"},
                "Existing output without manifest; use a new directory")
        (run / "src").mkdir()
        (run / "data/main").mkdir(parents=True)
        (run / "results").mkdir()
        (run / "logs").mkdir()
        relocations = load_relocations(repo)
        for name in SOURCE_HASHES:
            shutil.copyfile(resolve_artifact(repo, "src/" + name, relocations), run / "src" / name)
        shutil.copyfile(repo / "data/generations.jsonl", run / "data/generations.jsonl")
        (run / "launch_pinned.py").write_text(ADAPTER, encoding="utf-8")
        (run / "pip-freeze.txt").write_bytes(pip_freeze)
        save_json(manifest, config)
    require({p.name for p in (run / "src").iterdir()} == set(SOURCE_HASHES),
            "Unexpected file in copied source directory")
    require({p.name for p in run.iterdir()} <= {"src", "data", "results", "logs", "manifest.json",
            "status.json", "pip-freeze.txt", "launch_pinned.py", ".run.lock"} |
            {p.name for p in run.glob(".state-*")}, "Unexpected file in run root")
    for name, digest in SOURCE_HASHES.items():
        verify_hash(run / "src" / name, digest)
    verify_hash(run / "data/generations.jsonl", frozen["data/generations.jsonl"])
    verify_hash(run / "pip-freeze.txt", config["pip_freeze_sha256"])
    require((run / "launch_pinned.py").read_text(encoding="utf-8") == ADAPTER,
            "Pinned adapter changed")


def rows(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    require(not data or data.endswith(b"\n"), f"Truncated JSONL: {path}")
    return [json.loads(line) for line in data.splitlines()]


def index(records, expected):
    ids = [r["uid"] for r in records]
    require(all(type(uid) is int for uid in ids) and len(ids) == len(set(ids)) and set(ids) <= set(expected),
            "Invalid or duplicate UID")
    return {r["uid"]: r for r in records}


def validate(gen, nli, expected):
    g, n = index(rows(gen), expected), index(rows(nli), expected)
    require(set(n) <= set(g), "NLI without generation")
    for uid, r in g.items():
        require(r["question"] == expected[uid] and isinstance(r["prompt"], str) and r["prompt"],
                "Question/prompt mismatch")
        require(r["cfg"] == "B" and r["seed"] == 42 * 100000 + uid and r["gen_sample"] == SAMPLE,
                "Generation configuration mismatch")
        require(isinstance(r["samples"], list) and len(r["samples"]) == 10 and
                all(isinstance(s, str) for s in r["samples"]) and isinstance(r["greedy"], str),
                "Answer count/type mismatch")
        require(math.isfinite(r["t_sec"]) and r["t_sec"] >= 0, "Invalid timing")
        for prefix, count in [("greedy", 1), ("samples", 10)]:
            arrays = [r[prefix + "_" + key] for key in ["ids", "logprobs", "ntok", "eos_logprob", "stopped_by_eos"]]
            if prefix == "greedy":
                arrays = [[a] for a in arrays]
            require(all(len(a) == count for a in arrays), "Token block shape mismatch")
            for ids, lp, nt, eos, stopped in zip(*arrays):
                require(type(nt) is int and len(ids) == len(lp) == nt <= 16 and
                        all(type(i) is int and i >= 0 for i in ids) and all(math.isfinite(x) for x in lp),
                        "Token/logprob mismatch")
                require(type(stopped) is bool and (eos is not None) == stopped and
                        (eos is None or math.isfinite(eos)), "EOS mismatch")
    for uid, r in n.items():
        texts = list(dict.fromkeys(s.split("\n")[0].strip() for s in g[uid]["samples"]))
        require(r["variant"] == "qa" and r["texts"] == texts, "NLI text mismatch")
        require(len(r["M"]) == len(texts) and all(len(row) == len(texts) and
                all(type(v) is int and v in (0, 1, 2) for v in row) for row in r["M"]),
                "NLI matrix mismatch")
    return g, n


def artifact_paths(run, limit):
    return {"generation": run / "data/main" / ("generations_main_smoke.jsonl" if limit else "generations_main.jsonl"),
            "nli": run / "results" / ("nli_smoke_qa.jsonl" if limit else "nli_qa.jsonl"),
            "errors": run / "data/main/errors.jsonl"}


def signatures(paths):
    return {key: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for key, path in paths.items() for data in [path.read_bytes() if path.exists() else b""]}


def verify_checkpoint(paths, previous):
    active = previous["active_stage"]
    require(active in (None, "generation", "nli"), "Invalid checkpoint stage")
    require(set(previous["artifacts"]) == set(paths), "Invalid checkpoint artifacts")
    for key, path in paths.items():
        old = previous["artifacts"][key]
        data = path.read_bytes() if path.exists() else b""
        size = old["bytes"]
        require(type(size) is int and 0 <= size <= len(data), f"Checkpoint truncated: {key}")
        require(hashlib.sha256(data[:size]).hexdigest() == old["sha256"], f"Checkpoint prefix changed: {key}")
        if key != active and not (key == "errors" and active == "generation"):
            require(len(data) == size, f"Artifact changed outside active stage: {key}")


def checkpoint(run, paths, active=None, state="ready", code=None):
    save_json(run / "status.json", dict(active_stage=active, state=state, returncode=code,
                                        artifacts=signatures(paths)))


def launch(run, stage, budget, limit, dataset, paths, cache, lock_fd):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(RUBQ_JSON=str(dataset), MODEL_REVISIONS=json.dumps(MODEL_REVISIONS),
               MAIN_MAX_SEC=str(budget), NLI_MAX_SEC=str(budget), NLI_DATA=str(paths["generation"]),
               NLI_OUT_DIR=str(run / "results"), HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
               TRANSFORMERS_CACHE=str(cache / "hub"), HUGGINGFACE_HUB_CACHE=str(cache / "hub"),
               PYTHONDONTWRITEBYTECODE="1")
    script = "main_generate.py" if stage == "generation" else "run_nli.py"
    args = [sys.executable, str(run / "launch_pinned.py"), str(run / "src" / script), "--limit", str(limit)]
    if stage == "nli":
        args += ["--variant", "qa"]
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=run / "logs",
                                     prefix=stage + "_", suffix=".log", delete=False) as log:
        print(f"{stage}: {log.name}", flush=True)
        with subprocess.Popen(args, cwd=run, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace",
                              pass_fds=(lock_fd,)) as p:
            try:
                for line in p.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                return p.wait()
            except BaseException:
                p.terminate()
                p.wait()
                raise


def execute(args):
    require(sys.platform.startswith("linux"), "GPU CLI requires Linux (e.g. Kaggle)")
    repo = REPO.resolve()
    dataset = args.rubq_json.resolve()
    run = external_path(args.output, repo, dataset)
    cache = external_path(args.cache_dir or (run.parent / ".rubq-hf-cache"), repo, dataset)
    require(cache != run and cache not in run.parents and run not in cache.parents,
            "Cache and run must be separate")
    require(all(math.isfinite(v) and v >= 0 for v in (args.generation_seconds, args.nli_seconds)),
            "Time budgets must be finite and nonnegative")
    frozen = verify_repo(repo)
    expected = expected_questions(dataset, args.limit)
    env_info = environment()
    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    config = dict(rubq_reference_revision=RUBQ_SHA, rubq_sha256=RUBQ_HASH,
                  model_revisions=MODEL_REVISIONS, historical_model_revisions_known=False,
                  source_sha256=SOURCE_HASHES, wrapper_sha256=sha(Path(__file__)),
                  relocation_map_sha256=sha(repo / RELOCATION_MAP),
                  path_resolver_sha256=sha(Path(__file__).with_name("artifact_paths.py")),
                  prompt_reference_sha256=frozen["data/generations.jsonl"],
                  limit=args.limit, uids=list(expected), sample=SAMPLE, environment=env_info,
                  pip_freeze_sha256=hashlib.sha256(pip_freeze).hexdigest(),
                  **checkout_provenance(repo))
    if run.exists() and not (run / "manifest.json").is_file():
        require(run.is_dir() and {p.name for p in run.iterdir()} <= {".run.lock"},
                "Existing output without manifest; use a new directory")
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run) as lock_fd:
        safe_tree(run)
        try:
            prepare(run, repo, config, frozen, pip_freeze)
            paths = artifact_paths(run, args.limit)
            status = run / "status.json"
            if status.exists():
                verify_checkpoint(paths, read_json(status))
            else:
                require(not any(p.exists() for p in paths.values()), "Artifacts without checkpoint")
            g, n = validate(paths["generation"], paths["nli"], expected)
            for stage, budget in [("generation", args.generation_seconds), ("nli", args.nli_seconds)]:
                if set(g if stage == "generation" else n) == set(expected):
                    print(f"{stage}: complete, skipping model load", flush=True)
                    continue
                if stage == "nli":
                    require(set(g) == set(expected), "Generation must finish before NLI")
                verify_hash(dataset, RUBQ_HASH)
                checkpoint(run, paths, stage, "running")
                rc = launch(run, stage, budget, args.limit, dataset, paths, cache, lock_fd)
                safe_tree(run)
                verify_checkpoint(paths, read_json(status))
                g, n = validate(paths["generation"], paths["nli"], expected)
                complete = set(g if stage == "generation" else n) == set(expected)
                if rc == 2:
                    checkpoint(run, paths, state="incomplete", code=rc)
                    print(f"{stage}: incomplete (time limit or generation errors); rerun same configuration", flush=True)
                    return 2
                require(rc == 0 and complete, f"{stage} failed/incomplete: exit {rc}; inspect logs")
                checkpoint(run, paths)
            checkpoint(run, paths, state="complete", code=0)
            print("GPU RUN COMPLETE", flush=True)
            return 0
        finally:
            verify_repo(repo)
            verify_hash(dataset, RUBQ_HASH)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubq-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, help="External HF cache; default: sibling .rubq-hf-cache")
    parser.add_argument("--limit", type=int, default=5, help="5 by default; 0 explicitly requests all 1920")
    parser.add_argument("--generation-seconds", type=float, default=10800)
    parser.add_argument("--nli-seconds", type=float, default=2400)
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (RunError, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.CalledProcessError) as e:
        print(f"GPU RUN ERROR: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
