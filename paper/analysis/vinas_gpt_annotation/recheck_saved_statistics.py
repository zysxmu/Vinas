"""Independent read-only recomputation used during the 2026-10-28 audit.

Saved after execution, at the parent agent's request. Run from the workspace
root. This reads saved predictions and artifacts; it does not import the
evaluation implementation, fit heads, call encoders, rerun bootstrap, or write
evaluation outputs. The audit summary preserves the already observed results.
"""
from pathlib import Path
import csv
import json
import hashlib
import statistics
import collections
import datetime

base = Path('results/vinas_gpt_frozen_annotation_20261028')
e = base / 'evaluation'
rows = lambda p: list(csv.DictReader(p.open()))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
lock = json.loads((e / 'protocol.lock.json').read_text())
classes = lock['classes']
lookup = {c: i for i, c in enumerate(classes)}
models = ['composition_ridge_linear', 'kmer_3_5_ridge_linear', 'Vinas-BERT',
          'ViNAS-GPT', 'ViNAS-BERT+GPT', 'ViNAS-BERT+projected-BERT']
seeds = [20261008, 42, 215]
contrasts = [('ViNAS-GPT', 'Vinas-BERT'), ('ViNAS-BERT+GPT', 'Vinas-BERT'),
             ('ViNAS-BERT+GPT', 'ViNAS-GPT'),
             ('ViNAS-BERT+GPT', 'ViNAS-BERT+projected-BERT')]
computed = {}
counts = []
errors = []
for seed in seeds:
    p = rows(e / f'test_predictions_seed{seed}.csv')
    split = rows(e / f'split_seed{seed}.csv')
    assert len({r['row_id'] for r in p}) == len(p)
    expected = {r['row_id']: r for r in split if r['split'] == 'test'}
    assert set(expected) == {r['row_id'] for r in p}
    for r in p:
        assert all(r[k] == expected[r['row_id']][k]
                   for k in ['parent_group', 'host_genus', 'input_sha256'])
    tr = {r['input_sha256'] for r in split if r['split'] == 'train'}
    td = {r['input_sha256'] for r in split if r['split'] in ['train', 'dev']}
    affected = {r['parent_group'] for r in p if r['input_sha256'] in td}
    subsets = {
        'original_source_split': p,
        'exclude_training_seen_prefixes': [r for r in p if r['input_sha256'] not in tr],
        'exclude_training_development_seen_prefixes': [r for r in p if r['input_sha256'] not in td],
        'exclude_affected_test_sources': [r for r in p if r['parent_group'] not in affected],
    }
    for subset, data in subsets.items():
        n = collections.Counter(r['parent_group'] for r in data)
        counts.append({'seed': seed, 'subset': subset, 'cds': len(data),
                       'sources': len(n), 'classes': len({r['host_genus'] for r in data})})
        for model in models:
            cm = [[0.0] * 10 for _ in range(10)]
            for r in data:
                cm[lookup[r['host_genus']]][lookup[r[model]]] += 1 / n[r['parent_group']]
            true = [sum(r) for r in cm]
            pred = [sum(cm[i][j] for i in range(10)) for j in range(10)]
            f1 = [2 * cm[i][i] / (true[i] + pred[i]) if true[i] + pred[i] else 0 for i in range(10)]
            recall = [cm[i][i] / true[i] if true[i] else 0 for i in range(10)]
            computed[(seed, subset, model, 'source_equal_macro_F1')] = sum(f1) / 10
            computed[(seed, subset, model, 'source_equal_accuracy')] = sum(cm[i][i] for i in range(10)) / sum(true)
            computed[(seed, subset, model, 'source_equal_balanced_accuracy')] = sum(recall) / 10
metric_d = []
for r in rows(e / 'metrics_per_seed.csv'):
    key = (int(r['split_seed']), r['subset'], r['model'], r['metric'])
    d = abs(computed[key] - float(r['value']))
    metric_d.append(d)
    if d > 1e-12:
        errors.append(['metric', key, d])
summary_d = []
for r in rows(e / 'summary_mean_sd.csv'):
    vals = [computed[(s, r['subset'], r['model'], r['metric'])] for s in seeds]
    for k, v in [('mean', statistics.mean(vals)), ('sample_sd', statistics.stdev(vals))]:
        d = abs(v - float(r[k]))
        summary_d.append(d)
        if d > 1e-12:
            errors.append(['summary', r['model'], r['subset'], k, d])
    assert int(r['n_repeats']) == 3 and int(r['sd_ddof']) == 1
pair_d = []
for r in rows(e / 'paired_differences_per_seed.csv'):
    a, b = r['contrast'].split('_minus_')
    s, sub, m = int(r['split_seed']), r['subset'], r['metric']
    d = abs(computed[(s, sub, a, m)] - computed[(s, sub, b, m)] - float(r['delta']))
    pair_d.append(d)
    if d > 1e-12:
        errors.append(['pair', r['contrast'], s, sub, d])
pair_summary_d = []
for r in rows(e / 'paired_difference_summary.csv'):
    a, b = r['contrast'].split('_minus_')
    sub, m = r['subset'], r['metric']
    vals = [computed[(s, sub, a, m)] - computed[(s, sub, b, m)] for s in seeds]
    for k, v in [('mean', statistics.mean(vals)), ('sample_sd', statistics.stdev(vals))]:
        d = abs(v - float(r[k]))
        pair_summary_d.append(d)
        if d > 1e-12:
            errors.append(['pair_summary', r['contrast'], sub, k, d])
primary = []
for model in models:
    vals = [computed[(s, 'original_source_split', model, 'source_equal_macro_F1')] for s in seeds]
    primary.append({'model': model, 'values_seed20261008_42_215': vals,
                    'mean': statistics.mean(vals), 'sample_sd': statistics.stdev(vals)})
primary_pairs = []
for a, b in contrasts:
    vals = [computed[(s, 'original_source_split', a, 'source_equal_macro_F1')]
            - computed[(s, 'original_source_split', b, 'source_equal_macro_F1')] for s in seeds]
    primary_pairs.append({'contrast': a + '_minus_' + b, 'values': vals,
                          'mean': statistics.mean(vals), 'sample_sd': statistics.stdev(vals)})
complete = json.loads((e / 'COMPLETE.json').read_text())
head_checks = []
for receipt in sorted(e.glob('head_*.json')):
    r = json.loads(receipt.read_text())
    model = receipt.with_suffix('.npz')
    head_checks.append({'name': receipt.stem,
                        'protocol_matches': r['protocol_sha256'] == sha(e / 'protocol.lock.json'),
                        'model_hash_matches': r['model_sha256'] == sha(model),
                        'selected_lambda': r['selected_lambda']})
qc = rows(e / 'NUMERICAL_QC.csv')
res = [float(r['relative_normal_equation_residual']) for r in qc]
assert len(qc) == 9 and len({(r['split_seed'], r['model']) for r in qc}) == 9
for r in qc:
    assert r['status'] == 'PASS' and float(r['relative_normal_equation_residual']) < 1e-6
    receipt = json.loads((e / (f"head_seed{r['split_seed']}_{r['model'].replace('+', '_plus_')}.json")).read_text())
    assert float(r['selected_lambda']) == receipt['selected_lambda']
checks = {
    'classes': classes, 'metric_entries': len(metric_d), 'max_metric_abs_diff': max(metric_d),
    'summary_fields': len(summary_d), 'max_summary_abs_diff': max(summary_d),
    'paired_entries': len(pair_d), 'max_pair_abs_diff': max(pair_d),
    'pair_summary_fields': len(pair_summary_d), 'max_pair_summary_abs_diff': max(pair_summary_d),
    'errors': errors,
    'root_protocol_hash_matches': lock['root_protocol_sha256'] == sha(base / 'protocol.lock.json'),
    'complete_protocol_hash_matches': complete['protocol_sha256'] == sha(e / 'protocol.lock.json'),
    'complete_code_hash_matches': complete['script_sha256'] == sha(base / 'code/evaluate_annotation.py'),
    'head_checks': head_checks, 'qc_rows': len(qc), 'qc_residual_min': min(res), 'qc_residual_max': max(res),
}


def times(p):
    s = p.stat()
    return {'path': str(p),
            'mtime_utc': datetime.datetime.fromtimestamp(s.st_mtime, datetime.timezone.utc).isoformat(),
            'birth_utc': datetime.datetime.fromtimestamp(getattr(s, 'st_birthtime', s.st_mtime), datetime.timezone.utc).isoformat()}


timeline = [times(base / 'protocol.lock.json'), times(base / 'code/evaluate_annotation.py'),
            times(e / 'protocol.lock.json')] + [times(p) for p in sorted(e.glob('head_*.npz'))] + [times(e / 'COMPLETE.json')]
print(json.dumps({'checks': checks, 'primary': primary, 'primary_pairs': primary_pairs,
                  'counts': counts, 'timeline': timeline,
                  'stored_primary_pair_cis': [r for r in rows(e / 'paired_differences_per_seed.csv')
                                              if r['subset'] == 'original_source_split']},
                 ensure_ascii=False, indent=2))

# The following sensitivity/overlap inspection was also executed during the
# same read-only audit. It reads stored confidence limits without resampling.
import itertools

for r in rows(e / 'paired_difference_summary.csv'):
    if r['contrast'] in ['ViNAS-BERT+GPT_minus_Vinas-BERT', 'ViNAS-BERT+GPT_minus_ViNAS-BERT+projected-BERT']:
        print(json.dumps({k: r[k] for k in ['subset', 'contrast', 'mean', 'sample_sd']}, ensure_ascii=False))
source_sets = {s: {r['parent_group'] for r in rows(e / f'test_predictions_seed{s}.csv')} for s in seeds}
print('test_source_overlap', json.dumps({f'{a}|{b}': len(source_sets[a] & source_sets[b])
                                       for a, b in itertools.combinations(source_sets, 2)}))
for r in rows(e / 'paired_differences_per_seed.csv'):
    if r['subset'] == 'exclude_affected_test_sources' and r['contrast'] in [
            'ViNAS-BERT+GPT_minus_Vinas-BERT', 'ViNAS-BERT+GPT_minus_ViNAS-BERT+projected-BERT']:
        print(json.dumps({k: r[k] for k in ['split_seed', 'contrast', 'delta', 'ci95_low', 'ci95_high']}, ensure_ascii=False))
