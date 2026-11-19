"""Package existing annotation results; never runs inference or refits a model."""
from pathlib import Path
import hashlib
import json
import platform
import zipfile
import pandas as pd

OUT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    e = OUT / 'evaluation'
    complete = json.loads((e/'COMPLETE.json').read_text())
    enc = json.loads((OUT/'features/COMPLETE.json').read_text())
    pilot = json.loads((OUT/'features/PILOT.json').read_text())
    assert complete['status'] == 'COMPLETE_RETROSPECTIVE_ANNOTATION_COMPARISON'
    assert enc['status'] == 'COMPLETE' and enc['state_sha256_before'] == enc['state_sha256_after']
    all_metrics = pd.read_csv(e/'metrics_per_seed.csv')
    main = all_metrics.query("subset == 'original_source_split' and metric == 'source_equal_macro_F1'")
    mean_sd = pd.read_csv(e/'summary_mean_sd.csv').query("subset == 'original_source_split' and metric == 'source_equal_macro_F1'")
    table = main.pivot(index='model', columns='split_seed', values='value').reset_index()
    table.columns = ['model'] + [f'split_{c}' for c in table.columns[1:]]
    table = table.merge(mean_sd[['model','mean','sample_sd','n_repeats','sd_ddof']], on='model',validate='one_to_one')
    table['metric'] = 'source_equal_macro_F1'
    table['unit'] = 'fraction'
    table.to_csv(OUT/'MAIN_MODEL_COMPARISON.csv',index=False)
    pd.read_csv(e/'paired_differences_per_seed.csv').query("subset == 'original_source_split'").to_csv(OUT/'MAIN_PAIRED_COMPARISONS.csv',index=False)
    pd.read_csv(e/'paired_difference_summary.csv').query("subset == 'original_source_split'").to_csv(OUT/'MAIN_PAIRED_MEAN_SD.csv',index=False)
    metric_check = []
    for seed in (20261008,42,215):
        df = pd.read_csv(e/f'test_predictions_seed{seed}.csv',dtype={'row_id':str})
        assert df.row_id.is_unique
        metric_check.append({'split_seed':seed,'n_test_records':len(df),'n_test_sources':df.parent_group.nunique()})
    run = {'status':'COMPLETE_RETROSPECTIVE_ANNOTATION_EXPERIMENT',
           'independent_health_application_status':'NOT_ESTABLISHED',
           'new_frozen_GPT_input_encodings':11804,'n_CDS_records':11897,'n_sources':397,'n_host_genera':10,
           'new_downstream_head_families':9,'fixed_regularization_candidates_per_family':4,
           'existing_BERT_composition_kmer_heads_refitted':0,
           'existing_predictions_reused':True,'new_backbone_training_runs':0,'new_sequences_generated':0,
           'new_clinical_or_infection_predictions':0,'server_connections':0,'server_gpu_hours':0,'paid_compute':False,
           'local_device':'Apple MPS FP32 inference; CPU ridge heads',
           'MPS_encoding_loop_seconds':pilot['elapsed_seconds']+enc['elapsed_seconds'],
           'encoding_time_scope':'forward and cache loops only; excludes checkpoint decompression, model loading, final hashing and packaging',
           'CPU_evaluation_wall_seconds':complete['wall_seconds'],'splits':metric_check,
           'root_protocol_file_sha256':sha(OUT/'protocol.lock.json'),'evaluation_protocol_sha256':sha(e/'protocol.lock.json'),
           'encoder_script_sha256':sha(OUT/'code/encode_annotation.py'),
           'evaluation_script_sha256':sha(OUT/'code/evaluate_annotation.py'),
           'feature_cache':{'path':'features/gpt_embeddings.npz','sha256':sha(OUT/'features/gpt_embeddings.npz'),'bytes':(OUT/'features/gpt_embeddings.npz').stat().st_size},
           'primary_result_scope':'existing closed ten-genus annotation, source-weighted per-CDS decisions; not a patient/therapy result',
           'numerical_warning':'Existing macOS BLAS path emitted floating-point status warnings. All selected heads/scores finite; independently computed normal-equation residuals <1e-14; no extra fitting.'}
    (OUT/'RUN_MANIFEST.json').write_text(json.dumps(run,ensure_ascii=False,indent=2))
    # Review package intentionally excludes large cached embeddings, checkpoint,
    # duplicate SQLite data and biological sequence files.
    files=[]
    for p in OUT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:
            continue
        rel=p.relative_to(OUT)
        if p.suffix in ('.pt','.sqlite','.tmp') or rel.as_posix() in ('features/gpt_embeddings.npz','features/progress.json','FILE_MANIFEST.csv','PACKAGE_RECEIPT.json'):
            continue
        files.append(p)
    files.sort()
    records=[{'path':p.relative_to(OUT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
    pd.DataFrame(records).to_csv(OUT/'FILE_MANIFEST.csv',index=False)
    target=OUT.parent/'ViNAS_GPT_Frozen_Annotation_20261028_Review.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[OUT/'FILE_MANIFEST.csv']:
            z.write(p,arcname=p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for row in records:
            assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
    receipt={'path':str(target),'bytes':target.stat().st_size,'sha256':sha(target),'files':len(files)+1,'CRC_and_member_SHA256':'PASS',
             'large_feature_cache':'features/gpt_embeddings.npz; available separately in original project',
             'reproducibility':'review archive contains results/code/heads, not all upstream weights and frozen original inputs; METHODS_CN.md states required existing resources'}
    (OUT/'PACKAGE_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
