"""Read-only checks of published bytes and main-run artifact contracts."""
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import pytest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rubq_answer_form_check.pipeline.artifact_paths import load_relocations, resolve_artifact, verified_sources

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_rows(path):
    with (ROOT / path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    ids = [row["uid"] for row in rows]
    assert all(type(uid) is int for uid in ids), path
    assert len(ids) == len(set(ids)), f"Duplicate UID in {path}"
    return {row["uid"]: row for row in rows}


def check_hash(path, expected):
    assert path.is_file(), f"Missing frozen file: {path}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed bytes: {path}"


SNAPSHOT = read_json("tests/frozen_sha256.json")["sha256"]


@pytest.fixture(scope="module")
def relocations():
    return load_relocations(ROOT)


@pytest.mark.parametrize("path", sorted(SNAPSHOT))
def test_frozen_bytes(path, relocations):
    check_hash(resolve_artifact(ROOT, path, relocations), SNAPSHOT[path])


def test_research_source_bytes():
    assert len(verified_sources(ROOT, load_relocations(ROOT))) == 27


def test_published_manifests():
    main = read_json("results/main_v2/manifest.json")
    blind = read_json("results/blind_100/manifest.json")
    # External RuBQ data is not shipped in the repository.
    external = "/kaggle/working/RuBQ_v2_official/RuBQ_2.0/RuBQ_2.0_test.json"
    assert set(main["inputs"]) == {
        "data/main/generations_main.jsonl", "results/main/nli_qa.jsonl", external}
    for path, expected in main["inputs"].items():
        if path != external:
            check_hash(ROOT / path, expected)
    for folder, manifest in (("results/main_v2", main), ("results/blind_100", blind)):
        for path, expected in manifest["outputs"].items():
            check_hash(ROOT / folder / path, expected)
    assert blind["manual_sha"] == blind["outputs"]["manual_final.xlsx"]


@pytest.fixture(scope="module")
def main_rows():
    return (read_rows("data/main/generations_main.jsonl"),
            read_rows("results/main/nli_qa.jsonl"),
            read_rows("results/main_v2/labels_match192_main.jsonl"))


def test_main_uid_alignment(main_rows):
    generations, nli, labels = main_rows
    assert len(generations) == 1920
    assert generations.keys() == nli.keys() == labels.keys()


def test_generation_and_nli_contract(main_rows):
    generations, nli, _ = main_rows
    for uid, row in generations.items():
        assert isinstance(row["greedy"], str), uid
        assert len(row["greedy_ids"]) == len(row["greedy_logprobs"]) == row["greedy_ntok"], uid
        assert all(math.isfinite(v) for v in row["greedy_logprobs"]), uid
        fields = ("samples", "samples_ids", "samples_logprobs", "samples_ntok",
                  "samples_eos_logprob", "samples_stopped_by_eos")
        assert all(len(row[field]) == 10 for field in fields), uid
        for ids, probs, ntok in zip(row["samples_ids"], row["samples_logprobs"], row["samples_ntok"]):
            assert len(ids) == len(probs) == ntok, uid
            assert all(math.isfinite(v) for v in probs), uid
        record = nli[uid]
        assert record["variant"] == "qa", uid
        texts = list(dict.fromkeys(s.split("\n")[0].strip() for s in row["samples"]))
        assert record["texts"] == texts, uid
        matrix = record["M"]
        assert len(matrix) == len(texts), uid
        assert all(len(line) == len(texts) for line in matrix), uid
        assert all(type(v) is int and v in (0, 1, 2) for line in matrix for v in line), uid


def test_main_label_contract(main_rows):
    _, _, labels = main_rows
    for uid, row in labels.items():
        assert row["kind"] in {"entity", "number", "date", "string"}, uid
        assert all(type(row[k]) is int and row[k] in (0, 1) for k in ("v2_main", "v2_soft")), uid
        assert row["v2_main"] <= row["v2_soft"], uid
    assert sum(r["v2_main"] for r in labels.values()) == 678
    assert sum(1 - r["v2_main"] for r in labels.values()) == 1242
    h3 = read_json("results/main_v2/h3.json")
    assert h3["n"] == len(labels)
    assert h3["error_rate"] == 1242 / 1920
    assert h3["params"] == {"B": 10000, "seed": 20261006, "margin": 0.03}
    assert h3["h3_holds"] is False


def uid_set(values, n):
    assert all(type(uid) is int for uid in values)
    assert len(values) == len(set(values)) == n
    return set(values)


def test_frozen_subsets(main_rows):
    pool = set(main_rows[0])
    split = read_json("data/subsets/threshold_split.json")
    calibration = uid_set(split["calibration"], 960)
    holdout = uid_set(split["holdout"], 960)
    assert not calibration & holdout
    assert calibration | holdout == pool
    subsets = {}
    for name, n in (("manual_check_uids", 200), ("manual_check_192_uids", 100),
                    ("blind_100_uids", 100), ("config_a_check_uids", 500)):
        subset = read_json(f"data/subsets/{name}.json")
        assert subset["n"] == n
        subsets[name] = uid_set(subset["uids"], n)
        assert subsets[name] <= pool
    for a, b in combinations(("manual_check_uids", "manual_check_192_uids", "blind_100_uids"), 2):
        assert not subsets[a] & subsets[b]
    blind = read_rows("results/blind_100/all_labels.jsonl")
    assert set(blind) == subsets["blind_100_uids"]
    for uid, row in blind.items():
        assert row["manual"] in (0, 1, "?"), uid
        assert all(type(row[k]) is int and row[k] in (0, 1) for k in ("v1", "v2_strict", "v2_soft")), uid
        assert row["greedy"] == main_rows[0][uid]["greedy"], uid
        assert row["v2_strict"] == main_rows[2][uid]["v2_main"], uid
    defined = [r for r in blind.values() if r["manual"] in (0, 1)]
    assert len(defined) == 98
    assert sum(r["manual"] == 0 for r in defined) == 55
    assert sum(r["manual"] == 1 for r in defined) == 43
    assert sum(r["manual"] != r["v2_strict"] for r in defined) == 6
    assert sum(r["manual"] == 0 and r["v2_strict"] == 1 for r in defined) == 0


def test_hash_checker_rejects_modified_bytes(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"original")
    expected = hashlib.sha256(b"original").hexdigest()
    check_hash(path, expected)
    path.write_bytes(b"modified")
    with pytest.raises(AssertionError, match="Changed bytes"):
        check_hash(path, expected)


def test_uid_reader_rejects_duplicates(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text('{"uid": 7}\n{"uid": 7}\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="Duplicate UID"):
        read_rows(path)
