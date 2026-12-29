"""CPU replay of the frozen RuBQ v2 experiment. No model inference.
Orchestration extracted from the verified control notebook; numerical functions are unchanged.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[1]
RUBQ_SHA = 'fade3eae6a4807c35b19cfce20dfa805fc8c0cdf'
REFERENCE = REPO / 'results/main_v2'
EXPECTED_FILES = {'src/analyze_nli.py': '2d243de39e58f6e33d49657277652062397ecb713a9d23e5fd477db250522a0a', 'src/check_calculator.py': 'd719c1356b36b172bc6ebb013593f9e4997341d84558b596d31824ac14a35807', 'src/freeze_subsets.py': '883cf7355f8dfb3cf557ce8d052110afd9be68e39c58840871b1d7c391935da6', 'src/gen_utils.py': 'e766074c80124325930a556922d2f7f4ef6e50fa46f878f604101362b4b951c7', 'src/main_check.py': '952c3346903b53e872e425ecc4c16b0c8fada8f2912da90bf19cea01e9ebd990', 'src/main_checks.py': '732172167d21e2167d72aeae1d23f910e438e75c8cfd3b475301ad27f51dde59', 'src/main_generate.py': '0c89755721d2c6bfcd0ee83651d00374903a32db39120811a80835e71ff63c30', 'src/main_params.py': '30629b55191d9da88c3ff11f6ebfba9a235213cbf2c62bf80832a91efc0f462e', 'src/main_results.py': '8af06b58b23926b8ff41a93434ce7405648a7ab57f6e14b41113a1fd63d5c219', 'src/main_signals.py': '961c94e3e4a7d2727f2eb6527a77b0787d2d59a154a47031d284945b3cd17c2b', 'src/manual_check_table.py': '934163cb4e14eddc665351016478566b7ade2e2a542bea04457713a0e9682440', 'src/manual_check_table_192.py': '2d6bbf26ed70bf312a6ba16ac4d35fea2ff8fb12de507f49fcb9931123ee616a', 'src/match.py': 'e1364df23d1ceb5d21ed9eca318d652e0ce5a2da40e95aacd96ddc353b473897', 'src/match_192.py': 'ea82378d2ac866b1211ada38034fc178d7f165957a677a029c763f53428413a7', 'src/match_robust.py': 'aed8b499b6ef20f5ab820c599ff058d4aaf674299d8b92411790d0a69f5f2b89', 'src/metrics.py': 'd1fac73f5d47405dc4643150fb8edd8017519375b913b90e8a6431f236ce04c4', 'src/nli_core.py': '931df5af7a794aedbf195f23ef8cd7fdb8d64952c1cd7f6dbc5dc69dc0ce712c', 'src/run_nli.py': '93202f1363b3e0b39d4df66ea955c4f77c51957a7d0ad385f42d82dfe02b7ea8', 'src/run_sc.py': '39326b64c2694ae3e2f91f827f62b0c734ffed446ead09fbb931456eb1e8114a', 'src/signals.py': '49b7467280842898a3b522b5ba8bee8ff692ce578818c97bf61f0642a0218da5', 'src/sp_check_eos.py': '0645959c1420ecdd028466c19c0ff4972db4399893d616537c842584c562b620', 'src/sp_common.py': 'ca7a53b288f0490e2072e4a12c0b1402c17248f69ca11376679d0aa1ff192f06', 'src/sp_generate.py': '448fc25f3250ac514133435232e1997320ed3506cb1a6fc7271ae60014e5b640', 'src/sp_metrics.py': 'b768d4cfe01ed53354a1f1c8ead3bf55bc8c060ec0596c821a5678d4049875f9', 'src/sp_select.py': 'ad9cc7678ee319f7a06087836f0c7dd92c8c850d16c0556923a811af016fbb6b', 'src/stability_k9.py': 'c42dea8c0fbc82db5ddc0bcfcad301dfee4a6c338d5bce45ad878f169099e723', 'src/step1_data.py': '56f384de4a90bcee7fec23471147b7f6252c681d9a643fa1184beeffd77ca47d', 'notebooks/step_main_results_v2.ipynb': '90a6636a2f543f448ed06764206c72ff2a30950dab4e4ac45669d8160e7c9298', 'results/main_v2/manifest.json': '97455204bc5897361af74598ed9ddec38bffec8f843434611cfaa0cfe1202ce4'}
OUTPUTS = ['labels_match192_main.jsonl', 'h3.json', 'secondary.json', 'cost_axis.json', 'sensitivity.json']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_hash(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'Checksum mismatch: {path}')


def validate_output(path, repo=REPO):
    path = Path(path).resolve()
    if path == repo or repo in path.parents:
        raise ValueError('Output must be outside the repository')
    if path.exists():
        raise FileExistsError(path)
    return path


def compare_outputs(reference, output):
    files = {name: {'reference_sha256': sha256(reference / name),
                    'replay_sha256': sha256(output / name)} for name in OUTPUTS}
    for item in files.values():
        item['sha256_equal'] = item['reference_sha256'] == item['replay_sha256']
    return {'files': files, 'exact_match': all(x['sha256_equal'] for x in files.values())}


def preflight(data):
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('Python 3.13 required')
    pins = dict(line.split('==', 1) for line in (REPO / 'requirements-replay.txt').read_text().splitlines() if line and not line.startswith('#'))
    actual = {k: md.version(k) for k in pins}
    if actual != pins:
        raise RuntimeError(f'Package mismatch: {actual}')
    for name, digest in EXPECTED_FILES.items():
        require_hash(REPO / name, digest)
    ref = json.loads((REFERENCE / 'manifest.json').read_text())
    if ref['rubq_sha'] != RUBQ_SHA or ref['status'] != 'completed':
        raise ValueError('Unexpected official manifest')
    for name, digest in ref['inputs'].items():
        require_hash(data if Path(name).is_absolute() else REPO / name, digest)
    for name, digest in ref['outputs'].items():
        require_hash(REFERENCE / name, digest)
    # Dataset identity is established by its recorded SHA-256, not a local clone name.
    return ref


def replay(DATA, OUT, repo_sha):
    os.chdir(REPO)
    os.environ['RUBQ_JSON'] = str(DATA)
    import sys, json, time
    sys.path.insert(0, 'src')

    import numpy as np
    import main_params as P
    import main_signals as S
    from match import match_lemma, q_kind, gold_strings
    from match_192 import correct_v2
    from metrics import correct
    from sp_common import load_jsonl, load_rubq

    rows = load_jsonl('data/main/generations_main.jsonl')
    rubq = load_rubq()
    nli_rows = load_jsonl('results/main/nli_qa.jsonl')
    nli = {r['uid']: r for r in nli_rows}
    uids = [r['uid'] for r in rows]
    assert len(uids) == len(set(uids)) == 1920
    assert len(nli_rows) == len(nli) == 1920 and set(nli) == set(uids)
    assert set(uids) <= set(rubq)
    assert all(len(r['samples']) == P.N_SAMPLES for r in rows)
    assert (P.BOOT_B, P.BOOT_SEED, P.MARGIN, P.N_SAMPLES) == (10000, 20261006, 0.03, 10)
    inputs = ['data/main/generations_main.jsonl', 'results/main/nli_qa.jsonl', os.environ['RUBQ_JSON']]
    manifest = dict(repo_sha=repo_sha, rubq_sha=RUBQ_SHA, started_utc=datetime.now(timezone.utc).isoformat(), python=sys.version, packages={x: md.version(x) for x in ['numpy','scipy','scikit-learn','pymorphy3','pymorphy3-dicts-ru']}, inputs={x:sha256(x) for x in inputs}, n=len(rows), bootstrap=dict(B=P.BOOT_B, seed=P.BOOT_SEED, margin=P.MARGIN), status='started')
    manifest['entrypoint_sha256'] = sha256(Path(__file__))
    manifest['requirements_sha256'] = sha256(REPO / 'requirements-replay.txt')
    manifest['repo_dirty'] = bool(subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip())
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    print(f'вопросов: {len(rows)}, в RuBQ: {len(rubq)}, NLI-вердиктов: {len(nli)}')

    def refs_of_q(q):
        refs = gold_strings(q)          # label + wd_names.ru + wd_names.en + wp_names
        at = q.get('answer_text', '').strip()
        if at and at not in refs and at.lower() != 'none':
            refs.append(at)
        return refs

    t0 = time.time()
    T = S.build_table(rows, rubq, nli, match_lemma)   # сигналы те же, что в основном прогоне
    print(f'build_table: {time.time() - t0:.0f} c')

    err_v1 = np.array([not correct(r['greedy'], rubq[r['uid']], match_lemma) for r in rows])
    err_v2 = np.array([not correct_v2(r['greedy'], refs_of_q(rubq[r['uid']]), q_kind(rubq[r['uid']]))
                       for r in rows])
    print(f"доля ошибок v1: {err_v1.mean():.3f} (контроль: 0.670 по main-results-v1)")
    print(f"доля ошибок v2: {err_v2.mean():.3f}")
    print(f"меток изменилось: {int((err_v1 != err_v2).sum())} из {len(rows)}")

    assert np.array_equal(T['uid'], np.array(uids))
    assert np.array_equal(T['err'], err_v1)
    assert round(float(err_v1.mean()), 3) == 0.670, 'v1 baseline mismatch'
    T['err'] = err_v2

    samp = S.sampling_signals(T)
    U = S.uncertainty_signals(T, samp)
    idx = S.boot_indices(len(T['err']), P.BOOT_B)   # n и сид те же, ресэмплы совпадают с основным прогоном

    h3 = dict(params=dict(B=P.BOOT_B, seed=P.BOOT_SEED, margin=P.MARGIN),
              semantic_entropy_undefined=int((~np.isfinite(samp['se'])).sum()),
              **S.h3_block(U, T['err'], idx))

    OLD = {'comparator': (0.825, [0.806, 0.843]), 'sc': (0.788, [0.768, 0.808]),
           'se': (0.788, [0.769, 0.807]), 'length': (0.623, [0.598, 0.648]),
           'mean_lp': (0.810, [0.790, 0.830])}
    print(f"{'сигнал':<12} {'v2 пересчёт':<24} {'v1 (main-results-v1)'}")
    for k, (a, c) in OLD.items():
        r = h3['auroc'][k]
        print(f"{k:<12} {r['auroc']:.3f} [{r['ci95'][0]:.3f}; {r['ci95'][1]:.3f}]   {a:.3f} [{c[0]:.3f}; {c[1]:.3f}]")
    print()
    for k in ('sc_minus_comparator', 'se_minus_comparator'):
        r = h3['h3'][k]
        print(f"{k}: {r['diff']:+.3f} [{r['ci95'][0]:.3f}; {r['ci95'][1]:.3f}] -> {r['outcome95']}")
    print('Исход H3:', h3['h3_statement'])



    sec = S.secondary_block({k: U[k] for k in ('comparator', 'sc', 'se', 'length', 'mean_lp', 'se_w')}, T, T['err'])
    curve = S.cost_axis(T, T['err'])
    combo = S.combination_block(T, U, T['err'], idx)

    for name, obj in (('h3.json', h3), ('secondary.json', sec),
                      ('cost_axis.json', dict(auroc_by_K=curve, cheap_combination=combo))):
        with open(OUT / name, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)

    ca = combo['combination_auroc']
    print(f"комбинация (logp + длина): {ca['auroc']:.3f} [{ca['ci95'][0]:.3f}; {ca['ci95'][1]:.3f}]  (v1: 0.823)")
    c = combo['combination_minus_best_sampling']
    print(f"комбинация минус лучший sampling ({combo['best_sampling_signal_by_point_auroc']}): "
          f"{c['diff']:+.3f} [{c['ci95'][0]:.3f}; {c['ci95'][1]:.3f}] -> {c['outcome95']}  (v1: +0.035 [0.021; 0.048])")
    print('SC по K:', {K: round(v['sc']['mean'], 3) for K, v in curve.items()}, ' (v1: плато около 0.788)')
    print('SE по K:', {K: round(v['se']['mean'], 3) for K, v in curve.items()})

    sens = {}
    keep = ~T['no_eos']
    idx_k = S.boot_indices(int(keep.sum()), P.BOOT_B)
    sens['without_greedy_answers_without_eos'] = dict(
        removed=int((~keep).sum()),
        **S.h3_block({k: v[keep] for k, v in U.items()}, T['err'][keep], idx_k))

    samp_d = S.sampling_signals(T, keep=~T['degen'])
    Ud = dict(U, sc=samp_d['sc'], se=samp_d['se'], se_w=samp_d['se_w'])
    sens['without_degenerate_samples'] = dict(
        degenerate_samples=int(T['degen'].sum()),
        questions_without_samples_left=int((~np.isfinite(samp_d['sc'])).sum()),
        **S.h3_block(Ud, T['err'], idx))

    with open(OUT / 'sensitivity.json', 'w', encoding='utf-8') as f:
        json.dump(sens, f, ensure_ascii=False, indent=1)

    for name, r in sens.items():
        a, b = r['h3']['sc_minus_comparator'], r['h3']['se_minus_comparator']
        print(f"{name}:")
        print(f"  SC {a['diff']:+.3f} [{a['ci95'][0]:.3f}; {a['ci95'][1]:.3f}] {a['outcome95']}")
        print(f"  SE {b['diff']:+.3f} [{b['ci95'][0]:.3f}; {b['ci95'][1]:.3f}] {b['outcome95']}")
    print('(v1: без вырожденных SC -0.042 [-0.054; -0.029], SE -0.046 [-0.060; -0.032])')

    with open(OUT / 'labels_match192_main.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            q = rubq[r['uid']]
            refs = refs_of_q(q)
            k = q_kind(q)
            f.write(json.dumps({'uid': r['uid'], 'kind': k,
                                'v2_main': int(correct_v2(r['greedy'], refs, k)),
                                'v2_soft': int(correct_v2(r['greedy'], refs, k, soft=True))},
                               ensure_ascii=False) + '\n')

    labels = load_jsonl(str(OUT / 'labels_match192_main.jsonl'))
    assert [r['uid'] for r in labels] == uids
    assert np.array_equal(np.array([not r['v2_main'] for r in labels]), err_v2)
    manifest['changed_labels'] = int((err_v1 != err_v2).sum())
    # Diagnostic per-question signals; official per-question reference is not available.
    np.savez_compressed(OUT / 'signals_replay.npz', uid=T['uid'], err_v1=err_v1, err_v2=err_v2, **U)
    assert np.array_equal(U['comparator'], -np.array([sum(r['greedy_logprobs']) for r in rows]))

    comparison = compare_outputs(REFERENCE, OUT)
    for name, digest in json.loads((REFERENCE / 'manifest.json').read_text())['outputs'].items():
        require_hash(REFERENCE / name, digest)
    (OUT / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    manifest['outputs'] = {p.name: sha256(p) for p in OUT.iterdir() if p.name != 'manifest.json'}
    manifest['status'] = 'completed' if comparison['exact_match'] else 'mismatch'
    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('EXACT MATCH:', comparison['exact_match'])
    return 0 if comparison['exact_match'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rubq-json', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the repository')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    data = args.rubq_json.resolve(strict=True)
    output = validate_output(args.output)
    preflight(data)
    repo_sha = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    output.mkdir(parents=True, exist_ok=False)
    return replay(data, output, repo_sha)


if __name__ == '__main__':
    raise SystemExit(main())
