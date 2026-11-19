#!/usr/bin/env python3
"""Frozen representations of already observed phage CDS for taxonomy annotation.

This entry point never samples, changes, or emits biological sequences. It uses
the archived model's forward/ln_f path and the existing mean readout, including
SOS, solely to export numerical embeddings of fixed common384 inputs.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
HISTORY = ROOT / 'GPTVirus_Project_History_20260917'
ARCHIVE = HISTORY / 'GPTVirus_Model_Data_20260921.zip'
WEIGHT = OUT / 'artifacts/ckpt_20260812.pt'
MEMBER = 'GPTVirus_Model_Data/ckpt_20260812.pt'
WEIGHT_SHA = '55b60b85ac8407fc8db5d3bb87a6c7a695e9b4e991ad41332344b837833ac6e1'
MODEL = ROOT / 'GPTVirus_FIGURE_DATA_PACKAGE/01_MODEL_PRETRAINING/model_virus.py'
META = MODEL.parent / 'data/meta.pkl'
MANIFEST = ROOT / 'health_vinas_20261012/cds_background_v1/legacy_completion/recovered_p2_20261013/extracted_original/ViNAS_P2_Recovered_Head_and_Splits_20261013/p2_host_annotation/frozen/manifest.csv'
MANIFEST_SHA = '061674cd38db1c659e1774f5dc55e2aac887b364061c50047db565185ccdb893'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)

def state_sha(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def extract_verified():
    receipt = OUT / 'artifacts/weight_receipt.json'
    if WEIGHT.exists() and receipt.exists():
        r = json.loads(receipt.read_text())
        if r['sha256'] == WEIGHT_SHA and WEIGHT.stat().st_size == r['bytes'] and WEIGHT.stat().st_mtime_ns == r['mtime_ns']:
            return r
    if not WEIGHT.exists():
        print('Extracting existing official checkpoint; no model download', flush=True)
        h = hashlib.sha256()
        tmp = WEIGHT.with_suffix('.pt.partial')
        with zipfile.ZipFile(ARCHIVE) as z, z.open(MEMBER) as src, tmp.open('wb') as dst:
            while True:
                block = src.read(8 * 1024 * 1024)
                if not block:
                    break
                h.update(block)
                dst.write(block)
        assert h.hexdigest() == WEIGHT_SHA, 'Official checkpoint SHA mismatch'
        tmp.replace(WEIGHT)
    else:
        assert sha(WEIGHT) == WEIGHT_SHA
    r = {'archive': str(ARCHIVE.relative_to(ROOT)), 'member': MEMBER,
         'sha256': WEIGHT_SHA, 'bytes': WEIGHT.stat().st_size,
         'mtime_ns': WEIGHT.stat().st_mtime_ns, 'verification': 'complete bytes SHA256 matched official identity'}
    write_json(receipt, r)
    return r

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261028)
    assert sha(MANIFEST) == MANIFEST_SHA
    d = pd.read_csv(MANIFEST, dtype={'row_id': str})
    assert len(d) == 11897 and d.row_id.is_unique
    for r in d[['input_sequence', 'input_sha256']].itertuples(index=False):
        assert hashlib.sha256(r.input_sequence.encode()).hexdigest() == r.input_sha256
        assert 0 < len(r.input_sequence) <= 384 and len(r.input_sequence) % 3 == 0
        assert set(r.input_sequence.upper()) <= set('ACGTU')
    u = d[['input_sha256', 'input_sequence']].drop_duplicates('input_sha256').copy()
    u['n_codons'] = u.input_sequence.str.len() // 3
    u = u.sort_values(['n_codons', 'input_sha256'], ascending=[False, True])
    definition = {'checkpoint_sha256': WEIGHT_SHA, 'model_source_sha256': sha(MODEL),
                  'tokenizer_sha256': sha(META), 'input_manifest_sha256': MANIFEST_SHA,
                  'input': 'unchanged natural phage CDS common384 coding orientation',
                  'readout': 'archived adapter mean over final ln_f states including SOS, no EOS or padding',
                  'species_ids': None, 'dtype': 'float32', 'n_rows': len(d),
                  'n_unique_inputs': len(u), 'new_training': False, 'new_sequences': 0}
    identity = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    definition['definition_sha256'] = identity
    def_path = OUT / 'features/FEATURE_MANIFEST.json'
    if def_path.exists():
        assert json.loads(def_path.read_text())['definition_sha256'] == identity
    else:
        write_json(def_path, definition)
    if (OUT / 'features/COMPLETE.json').exists():
        print('Reusing verified complete feature cache', flush=True)
        return
    extract_verified()
    # Only a trusted local tokenizer archive is read, never any downloaded pickle.
    with META.open('rb') as f:
        meta = pickle.load(f)
    print('Loading trusted official checkpoint with mmap, weights_only=True', flush=True)
    ckpt = torch.load(WEIGHT, map_location='cpu', mmap=True, weights_only=True)
    cfg = dict(ckpt['model_args'])
    assert cfg['vocab_size'] == meta['vocab_size'] == 69
    assert cfg['species_vocab_size'] == meta['species_vocab_size']
    write_json(OUT / 'artifacts/model_identity.json', {'model_args': cfg, 'saved_iter_num': ckpt.get('iter_num'),
                                                     'checkpoint_sha256': WEIGHT_SHA, 'tokenizer_sha256': sha(META)})
    spec = importlib.util.spec_from_file_location('vinas_archived_model_virus', MODEL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    state = {}
    for k, v in ckpt['model'].items():
        while k.startswith(('module.', '_orig_mod.')):
            k = k.split('.', 1)[1]
        state[k] = v
    with torch.device('meta'):
        model = module.GPT(module.GPTConfig(**cfg))
    load_info = model.load_state_dict(state, strict=True, assign=True)
    assert not load_info.missing_keys and not load_info.unexpected_keys
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before = state_sha(model)
    del ckpt, state
    gc.collect()
    if args.device == 'mps':
        assert torch.backends.mps.is_available()
    model = model.to(args.device)
    db = sqlite3.connect(OUT / 'features/unique_embeddings.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS embeddings (input_sha256 TEXT PRIMARY KEY, definition_sha256 TEXT NOT NULL, dim INTEGER NOT NULL, embedding BLOB NOT NULL)')
    have = {row[0] for row in db.execute('SELECT input_sha256 FROM embeddings WHERE definition_sha256=?', (identity,))}
    assert db.execute('SELECT COUNT(*) FROM embeddings WHERE definition_sha256<>?', (identity,)).fetchone()[0] == 0
    pending = u[~u.input_sha256.isin(have)]
    if args.pilot_only:
        pending = pending.head(64)
    total_new = len(pending)
    started = time.perf_counter()
    wall_start = time.time()
    processed = 0
    max_err = 0.0
    for _, group in pending.groupby('n_codons', sort=False):
        rows = list(group.itertuples(index=False))
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            tokens = []
            for r in batch:
                seq = r.input_sequence.upper().replace('T', 'U')
                tokens.append([meta['special_tokens']['sos']] + [meta['stoi'][seq[i:i+3]] for i in range(0, len(seq), 3)])
            x = torch.tensor(tokens, device=args.device, dtype=torch.long)
            captured = []
            handle = model.transformer.ln_f.register_forward_hook(lambda _m, _i, out: captured.append(out.detach()))
            try:
                with torch.inference_mode():
                    model(x, species_ids=None)
            finally:
                handle.remove()
            assert len(captured) == 1
            vectors = captured[0].mean(dim=1).float().cpu().numpy()
            assert vectors.shape == (len(batch), cfg['n_embd']) and np.isfinite(vectors).all()
            db.executemany('INSERT INTO embeddings VALUES (?,?,?,?)',
                           [(r.input_sha256, identity, cfg['n_embd'], v.tobytes()) for r, v in zip(batch, vectors)])
            db.commit()
            processed += len(batch)
            elapsed = time.perf_counter() - started
            progress = {'status': 'PILOT_RUNNING' if args.pilot_only else 'ENCODING',
                        'n_complete_unique': len(have) + processed, 'n_total_unique': len(u),
                        'n_new_this_run': processed, 'elapsed_seconds': elapsed,
                        'sequences_per_second': processed / elapsed,
                        'device': args.device, 'torch': torch.__version__, 'gpu_server_hours': 0,
                        'all_parameters_frozen': all(not p.requires_grad for p in model.parameters()),
                        'new_sequences_generated': 0, 'pid': os.getpid()}
            write_json(OUT / 'features/progress.json', progress)
            if processed == len(batch) or processed % 256 == 0 or processed == total_new:
                print(json.dumps(progress), flush=True)
            del x, captured, vectors
    after = state_sha(model)
    assert before == after, 'Parameter state unexpectedly changed'
    run = dict(progress) if processed else {'n_new_this_run': 0, 'elapsed_seconds': 0}
    run.update({'started_unix': wall_start, 'state_sha256_before': before, 'state_sha256_after': after,
                'all_parameters_frozen': True, 'model_eval': not model.training,
                'protocol_identity': identity, 'new_training_runs': 0, 'new_sequences_generated': 0})
    if args.pilot_only:
        run['status'] = 'PILOT_COMPLETE'
        run['estimated_remaining_forward_seconds'] = (len(u) - len(have) - processed) / (processed / run['elapsed_seconds'])
        write_json(OUT / 'features/PILOT.json', run)
    else:
        cached = {h: np.frombuffer(blob, dtype=np.float32).copy() for h, dim, blob in db.execute('SELECT input_sha256,dim,embedding FROM embeddings WHERE definition_sha256=?', (identity,))}
        assert len(cached) == len(u) and set(cached) == set(u.input_sha256)
        X = np.stack([cached[h] for h in d.input_sha256])
        np.savez_compressed(OUT / 'features/gpt_embeddings.npz', X=X, row_id=d.row_id.to_numpy(dtype=str),
                            input_sha256=d.input_sha256.to_numpy(dtype=str))
        run.update({'status': 'COMPLETE', 'n_records': len(d), 'n_unique_inputs': len(u),
                    'feature_dim': X.shape[1], 'feature_file_sha256': sha(OUT / 'features/gpt_embeddings.npz')})
        write_json(OUT / 'features/COMPLETE.json', run)
    db.close()
    print(json.dumps(run), flush=True)

if __name__ == '__main__':
    main()
