"""Explicit, hash-preserving relocations of frozen research sources and documents."""
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath

FROZEN_MANIFEST_HASH = "a55f6a85384b6561d004057821f06e6f299654ca8e77e991ae3aaf96c53f39a9"
RELOCATION_MAP = "tests/artifact_relocations.json"
SOURCE_HASHES = {
    'src/analyze_nli.py': '2d243de39e58f6e33d49657277652062397ecb713a9d23e5fd477db250522a0a',
    'src/check_calculator.py': 'd719c1356b36b172bc6ebb013593f9e4997341d84558b596d31824ac14a35807',
    'src/freeze_subsets.py': '883cf7355f8dfb3cf557ce8d052110afd9be68e39c58840871b1d7c391935da6',
    'src/gen_utils.py': 'e766074c80124325930a556922d2f7f4ef6e50fa46f878f604101362b4b951c7',
    'src/main_check.py': '952c3346903b53e872e425ecc4c16b0c8fada8f2912da90bf19cea01e9ebd990',
    'src/main_checks.py': '732172167d21e2167d72aeae1d23f910e438e75c8cfd3b475301ad27f51dde59',
    'src/main_generate.py': '0c89755721d2c6bfcd0ee83651d00374903a32db39120811a80835e71ff63c30',
    'src/main_params.py': '30629b55191d9da88c3ff11f6ebfba9a235213cbf2c62bf80832a91efc0f462e',
    'src/main_results.py': '8af06b58b23926b8ff41a93434ce7405648a7ab57f6e14b41113a1fd63d5c219',
    'src/main_signals.py': '961c94e3e4a7d2727f2eb6527a77b0787d2d59a154a47031d284945b3cd17c2b',
    'src/manual_check_table.py': '934163cb4e14eddc665351016478566b7ade2e2a542bea04457713a0e9682440',
    'src/manual_check_table_192.py': '2d6bbf26ed70bf312a6ba16ac4d35fea2ff8fb12de507f49fcb9931123ee616a',
    'src/match.py': 'e1364df23d1ceb5d21ed9eca318d652e0ce5a2da40e95aacd96ddc353b473897',
    'src/match_192.py': 'ea82378d2ac866b1211ada38034fc178d7f165957a677a029c763f53428413a7',
    'src/match_robust.py': 'aed8b499b6ef20f5ab820c599ff058d4aaf674299d8b92411790d0a69f5f2b89',
    'src/metrics.py': 'd1fac73f5d47405dc4643150fb8edd8017519375b913b90e8a6431f236ce04c4',
    'src/nli_core.py': '931df5af7a794aedbf195f23ef8cd7fdb8d64952c1cd7f6dbc5dc69dc0ce712c',
    'src/run_nli.py': '93202f1363b3e0b39d4df66ea955c4f77c51957a7d0ad385f42d82dfe02b7ea8',
    'src/run_sc.py': '39326b64c2694ae3e2f91f827f62b0c734ffed446ead09fbb931456eb1e8114a',
    'src/signals.py': '49b7467280842898a3b522b5ba8bee8ff692ce578818c97bf61f0642a0218da5',
    'src/sp_check_eos.py': '0645959c1420ecdd028466c19c0ff4972db4399893d616537c842584c562b620',
    'src/sp_common.py': 'ca7a53b288f0490e2072e4a12c0b1402c17248f69ca11376679d0aa1ff192f06',
    'src/sp_generate.py': '448fc25f3250ac514133435232e1997320ed3506cb1a6fc7271ae60014e5b640',
    'src/sp_metrics.py': 'b768d4cfe01ed53354a1f1c8ead3bf55bc8c060ec0596c821a5678d4049875f9',
    'src/sp_select.py': 'ad9cc7678ee319f7a06087836f0c7dd92c8c850d16c0556923a811af016fbb6b',
    'src/stability_k9.py': 'c42dea8c0fbc82db5ddc0bcfcad301dfee4a6c338d5bce45ad878f169099e723',
    'src/step1_data.py': '56f384de4a90bcee7fec23471147b7f6252c681d9a643fa1184beeffd77ca47d',
}


# Documentation digests from the published pre-relocation revision 9fece3e.
DOCUMENT_HASHES = {
    'src/analysis_plan.md': '2c789aee83d43a658479b6b089971e905cd83b4ab611e929cea4260d814535ba',
    'src/match_192.md': '15132a18978fd9e030a22a5e3268bd4bff5b70bcb4f775ec6fae996362eef20e',
    'src/core_signals.md': 'e52bbd430a1ff6b7001acbed1e623b138e14f3a4aa391d6dacfda41065c7c90e',
    'src/sampling_params.md': '7437fecf91903e5268626bd2c7309d9e5feee20b5ce569e67eeb09a84037595f',
    'src/main_checks.md': 'ad59dd442b6bc9cfd14ff4013c65aff5509e9e22a32dcb7b6561549bc74b462b',
    'src/main_results.md': '66f60098391d6c6bdb60aaf51326ece3d0bdbc280d5db7587fa05b1ea017f41e',
    'src/main_results_v2.md': '17de007983d5bc5c16d3c95420bc0380aa396e80d78b86c44a845483265d01bd',
}
DOCUMENT_TARGETS = {
    'src/analysis_plan.md': 'docs/protocol/analysis_plan.md',
    'src/match_192.md': 'docs/protocol/match_192.md',
    'src/core_signals.md': 'docs/research/core_signals.md',
    'src/sampling_params.md': 'docs/research/sampling_params.md',
    'src/main_checks.md': 'docs/research/main_checks.md',
    'src/main_results.md': 'docs/research/main_results.md',
    'src/main_results_v2.md': 'docs/research/main_results_v2.md',
}

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_hash(path, digest):
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def relative_path(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"Invalid repository path: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or p.as_posix() != name or name == ".":
        raise ValueError(f"Invalid repository path: {name!r}")
    return p


def repository_path(repo, name):
    path = repo
    for part in relative_path(name).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlink in protected path: {path}")
    return path


def resolve_artifact(repo, original, relocations):
    """Resolve exactly one registered location; never search by basename."""
    old = repository_path(repo, original)
    if original in relocations:
        path = repository_path(repo, relocations[original])
        if old.exists():
            raise ValueError(f"Both original and relocated path present: {original}")
    else:
        path = old
    if not path.is_file():
        raise ValueError(f"Missing protected file: {path}")
    return path


def load_relocations(repo):
    """Validate the entire map and all registered moves against frozen digests."""
    repo = Path(repo).resolve()
    require_hash(repository_path(repo, "tests/frozen_sha256.json"), FROZEN_MANIFEST_HASH)
    payload = json.loads(repository_path(repo, RELOCATION_MAP).read_text(encoding="utf-8"),
                         object_pairs_hook=unique_object)
    if (not isinstance(payload, dict) or set(payload) != {"version", "relocations"}
            or type(payload["version"]) is not int or payload["version"] != 1
            or not isinstance(payload["relocations"], dict)):
        raise ValueError("Invalid relocation map schema")
    relocations = payload["relocations"]
    targets = set()
    for original, target in relocations.items():
        if original not in SOURCE_HASHES and original not in DOCUMENT_HASHES:
            raise ValueError(f"Relocation not permitted: {original}")
        p = relative_path(target)
        if original in DOCUMENT_TARGETS:
            valid = target == DOCUMENT_TARGETS[original]
        else:
            valid = (p.parts[:2] == ("src", "rubq_answer_form_check")
                     and len(p.parts) >= 3 and p.name == PurePosixPath(original).name)
        if not valid:
            raise ValueError(f"Invalid relocation target: {target}")
        if target.casefold() in targets:
            raise ValueError(f"Duplicate relocation target: {target}")
        targets.add(target.casefold())
        require_hash(resolve_artifact(repo, original, relocations),
                     (SOURCE_HASHES if original in SOURCE_HASHES else DOCUMENT_HASHES)[original])
    # Also verify documents that have not yet been registered as moved.
    for original, digest in DOCUMENT_HASHES.items():
        if original not in relocations:
            require_hash(resolve_artifact(repo, original, relocations), digest)
    return relocations


def verified_sources(repo, relocations):
    paths = {name: resolve_artifact(repo, name, relocations) for name in SOURCE_HASHES}
    for name, path in paths.items():
        require_hash(path, SOURCE_HASHES[name])
    return paths


def stage_sources(repo, destination):
    """Materialize verified source bytes for the historical flat imports."""
    if not destination.is_dir() or any(destination.iterdir()):
        raise ValueError("Source staging directory must be empty")
    for name, path in verified_sources(repo, load_relocations(repo)).items():
        target = destination / Path(name).name
        shutil.copyfile(path, target)
        require_hash(target, SOURCE_HASHES[name])
