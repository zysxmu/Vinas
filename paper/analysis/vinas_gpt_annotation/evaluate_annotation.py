"""CPU-only fixed-head comparison of cached natural-CDS representations.

This is a retrospective host-genus annotation comparison, not a clinical or
phage-infection evaluation. No encoder, sequence generator or remote resource
is loaded. Original predictions and split assignments are read-only inputs.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import platform
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
P2 = ROOT / "health_vinas_20261012/cds_background_v1/legacy_completion/recovered_p2_20261013/extracted_original/ViNAS_P2_Recovered_Head_and_Splits_20261013/p2_host_annotation"
OLD_RESULTS = ROOT / "results/vinas_experiments_final_20261028/source_grouped"
BERT_CACHE = ROOT / "health_vinas_20261012/health_decision_v2/legacy_completion/p2_forward_replay/embeddings.npz"
EXPECTED_MANIFEST_SHA = "061674cd38db1c659e1774f5dc55e2aac887b364061c50047db565185ccdb893"
EXPECTED_BERT_SHA = "684c266fe49d348bcf1c1016a7056ca49d98ec1dab85902a73d3b4413be0f95e"
EXPECTED_HEAD_CODE_SHA = "359d19176873a3b0b9e89a59c6a4b05f2a0b7b0ba26f71df7d6b7fc829709645"
SEEDS = (20261008, 42, 215)
OLD_MODELS = ("composition_ridge_linear", "kmer_3_5_ridge_linear", "Vinas-BERT")
NEW_MODELS = ("ViNAS-GPT", "ViNAS-BERT+GPT", "ViNAS-BERT+projected-BERT")
ALL_MODELS = OLD_MODELS + NEW_MODELS
CONTRASTS = (("ViNAS-GPT", "Vinas-BERT"),
             ("ViNAS-BERT+GPT", "Vinas-BERT"),
             ("ViNAS-BERT+GPT", "ViNAS-GPT"),
             ("ViNAS-BERT+GPT", "ViNAS-BERT+projected-BERT"))
BOOTSTRAP_SEED = 20261028
BOOTSTRAP_REPS = 5000
PROJECTION_SEED = 20261028
PROJECTION_DIM = 1024


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_string_frame(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def verify_root_protocol(path):
    """Fail closed if this implementation differs from the project-level lock."""
    require(path.is_file(), "Project protocol.lock.json is required before evaluation")
    lock = json.loads(path.read_text())
    aliases = {name: name for name in ALL_MODELS}
    aliases.update({"GPT": "ViNAS-GPT", "BERT": "Vinas-BERT",
                    "BERT+GPT": "ViNAS-BERT+GPT", "composition": "composition_ridge_linear",
                    "kmer": "kmer_3_5_ridge_linear",
                    "BERT+projected-BERT": "ViNAS-BERT+projected-BERT"})
    def canonical(names):
        require(all(name in aliases for name in names), "Unknown root-protocol model name")
        return [aliases[name] for name in names]
    require(lock.get("input_manifest_sha256") == EXPECTED_MANIFEST_SHA, "Root input identity mismatch")
    require(lock.get("split_seeds") == list(SEEDS), "Root split seeds differ")
    require((lock.get("n_cds"), lock.get("n_sources"), lock.get("n_classes")) == (11897, 397, 10),
            "Root sample/source/class count differs")
    require(sorted(canonical(lock.get("new_models", []))) == sorted(NEW_MODELS), "Root new-model set differs")
    require(sorted(canonical(lock.get("reused_models", []))) == sorted(OLD_MODELS), "Root reused-model set differs")
    require(lock.get("ridge_lambdas") == [.01, .1, 1., 10.], "Root regularization grid differs")
    require(lock.get("bootstrap_seed") == BOOTSTRAP_SEED and lock.get("bootstrap_replicates") == BOOTSTRAP_REPS,
            "Root bootstrap settings differ")
    require(lock.get("gpt_feature_dim") == PROJECTION_DIM, "Root GPT dimension differs")
    observed_pairs = []
    for contrast in lock.get("comparisons", []):
        pair = contrast.split(" minus ")
        require(len(pair) == 2, "Unrecognized root comparison definition")
        observed_pairs.append(tuple(canonical(pair)))
    require(sorted(observed_pairs) == sorted(CONTRASTS), "Root paired comparisons differ")
    control = lock.get("projection_control", {})
    require(canonical([control.get("name", "")]) == [NEW_MODELS[2]], "Root projection-control name differs")
    require((control.get("seed"), control.get("input_dim"), control.get("output_dim")) ==
            (PROJECTION_SEED, 768, PROJECTION_DIM), "Root projection dimensions/seed differ")
    require(control.get("distribution") == "Gaussian" and
            np.isclose(control.get("standard_deviation", -1), 1 / np.sqrt(768), rtol=1e-14, atol=0),
            "Root projection distribution differs")
    require(control.get("column_standardization") == "train-only source-weighted",
            "Root projection standardization differs")
    return lock


def align_cache(path, frame, *, expected_dim=None, require_input_identity=False):
    with np.load(path, allow_pickle=False) as cache:
        require("X" in cache and "row_id" in cache, f"Missing X/row_id: {path}")
        x = np.asarray(cache["X"])
        ids = np.asarray(cache["row_id"]).astype(str)
        require(x.ndim == 2 and len(x) == len(ids) == len(frame), "Cache row count mismatch")
        require(len(set(ids)) == len(ids), "Duplicate cache row_id")
        require(set(ids) == set(frame.row_id), "Cache row_id set differs from frozen manifest")
        require(np.issubdtype(x.dtype, np.floating) and np.isfinite(x).all(), "Nonfinite/nonfloating feature cache")
        if expected_dim is not None:
            require(x.shape[1] == expected_dim, "Unexpected feature dimension")
        order = pd.Index(ids).get_indexer(frame.row_id)
        if require_input_identity:
            if "input_sha256" in cache:
                observed = np.asarray(cache["input_sha256"]).astype(str)
                require(observed.shape == ids.shape, "Wrong input_sha256 shape")
                require(np.array_equal(observed[order], frame.input_sha256.to_numpy()),
                        "GPT input hashes differ from original common384 inputs")
            else:
                receipt_path = Path(path).parent / "FEATURE_MANIFEST.json"
                require(receipt_path.exists(), "GPT cache requires input_sha256 or FEATURE_MANIFEST.json")
                receipt = json.loads(receipt_path.read_text())
                require(receipt.get("input_manifest_sha256") == EXPECTED_MANIFEST_SHA,
                        "GPT feature receipt does not identify the frozen input manifest")
        return x[order].copy()


def scores_for(x, model):
    mean, scale, coef, intercept = model
    # einsum avoids a previously observed Mac BLAS warning path while applying
    # exactly the saved weighted-ridge equation; these are scores, not probabilities.
    scores = np.einsum("ij,jk->ik", (x - mean) / scale, coef, optimize=False) + intercept
    require(np.isfinite(scores).all(), "Nonfinite ridge score")
    return scores


def normal_equation_residual(x, y, weights, classes, lam, model):
    """Independent selected-head arithmetic check; no extra fitted model."""
    mean, scale, coef, intercept = model
    w = weights / weights.sum()
    z = (x - mean) / scale
    lookup = {label: i for i, label in enumerate(classes)}
    target = np.eye(len(classes))[[lookup[label] for label in y]]
    centered_target = target - intercept
    fitted = np.einsum("ij,jk->ik", z, coef, optimize=False)
    gradient = np.einsum("ij,ik->jk", z, w[:, None] * (fitted - centered_target), optimize=False) + lam * coef
    cross = np.einsum("ij,ik->jk", z, w[:, None] * centered_target, optimize=False)
    relative = float(np.linalg.norm(gradient) / max(float(np.linalg.norm(cross)), 1e-12))
    require(np.isfinite(relative) and relative < 1e-6, "Selected-head normal-equation residual failed")
    return relative


def bootstrap_draws(y, predictions, parents, classes, old):
    sources = sorted(set(parents))
    require(len(sources) > 1, "Insufficient sources for source bootstrap")
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(sources), size=(BOOTSTRAP_REPS, len(sources)))
    result = {}
    for name, pred in predictions.items():
        mats = np.stack([old.confusion(y[parents == s], pred[parents == s], classes,
                                      np.full((parents == s).sum(), 1 / (parents == s).sum()))
                         for s in sources])
        draws = np.empty(BOOTSTRAP_REPS)
        for start in range(0, BOOTSTRAP_REPS, 250):
            cm = mats[sampled[start:start + 250]].sum(axis=1)
            tp = np.diagonal(cm, axis1=1, axis2=2)
            den = cm.sum(axis=1) + cm.sum(axis=2)
            draws[start:start + len(cm)] = np.divide(
                2 * tp, den, out=np.zeros_like(tp), where=den != 0).mean(axis=1)
        result[name] = draws
    return result


def write_summary(rows, groups, value, path):
    table = pd.DataFrame(rows)
    summary = table.groupby(groups, as_index=False).agg(
        n_repeats=(value, "size"), mean=(value, "mean"),
        sample_sd=(value, lambda s: s.std(ddof=1)))
    require((summary.n_repeats == 3).all(), "A summary does not contain all three splits")
    summary["sd_ddof"] = 1
    summary["unit"] = "fraction"
    summary["repeat_level"] = "source_split_with_deterministic_downstream_fit"
    summary.to_csv(path, index=False)


def main(args):
    start = time.time()
    feature_path = Path(args.features).resolve()
    out = Path(args.out).resolve()
    require(feature_path.is_file(), f"GPT cache not ready: {feature_path}")
    require(out != OLD_RESULTS.resolve() and out != P2.resolve(), "Output must not overwrite old results")
    root_lock_path = PROJECT / "protocol.lock.json"
    root_protocol = verify_root_protocol(root_lock_path)
    manifest_path = P2 / "frozen/manifest.csv"
    protocol_path = P2 / "frozen/protocol_frozen.json"
    code_path = P2 / "host_baselines.py"
    require(sha(manifest_path) == EXPECTED_MANIFEST_SHA, "Original manifest identity mismatch")
    require(sha(BERT_CACHE) == EXPECTED_BERT_SHA, "Original BERT cache identity mismatch")
    require(sha(code_path) == EXPECTED_HEAD_CODE_SHA, "Original ridge implementation changed")
    frame = read_string_frame(manifest_path)
    protocol = json.loads(protocol_path.read_text())
    classes = protocol["class_vocabulary"]
    require(len(frame) == 11897 and frame.row_id.is_unique, "Unexpected frozen row set")
    require(frame.parent_group.nunique() == 397 and len(classes) == 10, "Unexpected source/class set")
    require(frame.groupby("parent_group").host_genus.nunique().max() == 1, "Inconsistent source labels")
    require(protocol["probe_grid"] == [.01, .1, 1., 10.], "Original ridge grid changed")
    gpt = align_cache(feature_path, frame, expected_dim=PROJECTION_DIM, require_input_identity=True)
    bert = align_cache(BERT_CACHE, frame, expected_dim=768)
    # Generated independently of sequence labels, splits, and test outcomes.
    # This adds no measurements: it matches fusion dimension but changes the
    # effective ridge regularization geometry after per-column standardization.
    projection = np.random.default_rng(PROJECTION_SEED).normal(
        loc=0., scale=1 / np.sqrt(768), size=(768, PROJECTION_DIM))
    projected_bert = np.einsum("ij,jk->ik", bert, projection, optimize=True)
    require(np.isfinite(projected_bert).all(), "Nonfinite projected-BERT control")
    features = {"ViNAS-GPT": gpt,
                "ViNAS-BERT+GPT": np.concatenate([bert, gpt], axis=1),
                "ViNAS-BERT+projected-BERT": np.concatenate([bert, projected_bert], axis=1)}
    spec = importlib.util.spec_from_file_location("frozen_original_host_baselines", code_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    y, parents = frame.host_genus.to_numpy(), frame.parent_group.to_numpy()

    split_tables, reused_predictions = {}, {}
    expected_metadata = frame[["row_id", "parent_group", "host_genus", "input_sha256"]]
    for seed in SEEDS:
        split_path = OLD_RESULTS / f"split_seed{seed}.csv"
        split = read_string_frame(split_path)
        require(split.row_id.is_unique and set(split.row_id) == set(frame.row_id), "Split ID mismatch")
        split = split.set_index("row_id").loc[frame.row_id].reset_index()
        require(split[expected_metadata.columns].equals(expected_metadata), "Split metadata mismatch")
        require(set(split.split) == {"train", "dev", "test"}, "Unexpected split names")
        require(split.groupby("parent_group").split.nunique().max() == 1, "Source crosses split")
        split_tables[seed] = split
        old_pred = read_string_frame(OLD_RESULTS / f"test_predictions_seed{seed}.csv")
        test_ids = split.loc[split.split == "test", "row_id"]
        require(old_pred.row_id.is_unique and set(old_pred.row_id) == set(test_ids), "Old test prediction ID mismatch")
        old_pred = old_pred.set_index("row_id").loc[test_ids].reset_index()
        require(old_pred[expected_metadata.columns].equals(
            split.loc[split.split == "test", expected_metadata.columns].reset_index(drop=True)),
            "Old prediction labels/source/hash mismatch")
        for model in OLD_MODELS:
            require(model in old_pred and set(old_pred[model]) <= set(classes), "Missing/invalid old class prediction")
        reused_predictions[seed] = old_pred

    identity = {
        "task": "Retrospective natural-phage CDS host-genus annotation",
        "root_protocol_sha256": sha(root_lock_path),
        "not_clinical_validation": True,
        "input_manifest_sha256": EXPECTED_MANIFEST_SHA,
        "gpt_cache_sha256": sha(feature_path), "gpt_feature_dim": int(gpt.shape[1]),
        "bert_cache_sha256": EXPECTED_BERT_SHA, "bert_feature_dim": 768,
        "original_ridge_code_sha256": EXPECTED_HEAD_CODE_SHA,
        "evaluation_code_sha256": sha(__file__),
        "split_seeds": list(SEEDS), "training_seed": None,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPS,
        "classes": classes, "ridge_lambdas": protocol["probe_grid"],
        "selection": "train-only source-weighted standardization; development source-equal macro-F1; ascending-lambda tie break at1e-12; no train+dev refit",
        "fusion": "concatenate existing BERT and GPT vectors; same per-coordinate train-only scaling and same ridge grid; no learned branch weights",
        "projection_control": {**root_protocol["projection_control"],
            "projection_matrix_dtype": str(projection.dtype),
            "projection_matrix_raw_sha256": hashlib.sha256(projection.tobytes(order="C")).hexdigest(),
            "interpretation": "BERT plus a fixed label-independent linear projection of the same BERT features; no new information; matches1792feature columns but changes effective ridge regularization; not a complete control for all pretraining/model-size differences"},
        "score_definition": "unbounded linear ridge class scores; not probabilities",
        "primary": "source-equal macro-F1 over fixed ten classes",
        "subsets": ["original_source_split", "exclude_training_seen_prefixes",
                    "exclude_training_development_seen_prefixes", "exclude_affected_test_sources"],
        "bootstrap": "paired whole-parent-source resampling within each split/subset; fixed ten classes including zero-F1 absent classes",
        "summary": "within-split paired differences first; mean and sample SD across three source splits; no ensemble and no pooled confidence interval",
        "new_head_families_total": 9, "candidate_ridge_solutions_total": 36,
        "limits": "Historical data already inspected; source split does not establish homology separation or pretraining independence; published host annotations do not measure strain-level infection or health benefit",
        "old_input_sha256": {f"{kind}_seed{seed}.csv": sha(OLD_RESULTS / f"{kind}_seed{seed}.csv")
                             for seed in SEEDS for kind in ("split", "test_predictions")},
    }
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / "protocol.lock.json"
    if lock_path.exists():
        require(json.loads(lock_path.read_text()) == identity, "Existing output protocol differs; use a new directory")
    else:
        require(not any(out.iterdir()), "Refusing to write into an unrelated nonempty directory")
        dump(lock_path, identity)
    if (out / "COMPLETE.json").exists():
        print("Completed matching annotation comparison retained; no refit.")
        return
    projection_path = out / "projected_bert_matrix.npz"
    if projection_path.exists():
        with np.load(projection_path, allow_pickle=False) as stored_projection:
            require(np.array_equal(stored_projection["projection"], projection), "Saved projection differs from fixed control")
    else:
        np.savez_compressed(projection_path, projection=projection, seed=np.asarray(PROJECTION_SEED),
                            input_dim=np.asarray(768), output_dim=np.asarray(PROJECTION_DIM))
    dump(out / "projection_control.json", {**identity["projection_control"],
        "matrix_file": projection_path.name, "matrix_file_sha256": sha(projection_path),
        "protocol_sha256": sha(lock_path)})

    metric_rows, selection_rows, interval_rows, pair_rows, recall_rows, count_rows = [], [], [], [], [], []
    fitted_now, numerical_rows = 0, []
    for seed in SEEDS:
        split = split_tables[seed]
        ii = {part: np.flatnonzero(split.split.to_numpy() == part) for part in ("train", "dev", "test")}
        tr, dv, te = (ii[part] for part in ("train", "dev", "test"))
        for part, inds in ii.items():
            count_rows.append(dict(split_seed=seed, split=part, n_cds=len(inds), n_sources=len(set(parents[inds]))))
        require(set(y[dv]) <= set(y[tr]) and set(y[te]) <= set(y[tr]), "A class is absent from training")
        split.to_csv(out / f"split_seed{seed}.csv", index=False)
        saved = reused_predictions[seed].copy()
        predictions = {name: saved[name].to_numpy() for name in OLD_MODELS}
        test_scores = {}
        w, dw = old.source_weights(parents[tr]), old.source_weights(parents[dv])
        for name, x in features.items():
            stem = f"head_seed{seed}_{name.replace('+', '_plus_')}"
            model_path, receipt_path = out / f"{stem}.npz", out / f"{stem}.json"
            if model_path.exists() and receipt_path.exists():
                head_receipt = json.loads(receipt_path.read_text())
                require(head_receipt["protocol_sha256"] == sha(lock_path), "Saved head belongs to another protocol")
                require(head_receipt["model_sha256"] == sha(model_path), "Saved head bytes changed")
                with np.load(model_path, allow_pickle=False) as model_cache:
                    require(np.array_equal(model_cache["classes"].astype(str), np.asarray(classes)), "Saved head class order differs")
                    model = tuple(model_cache[k].copy() for k in ("mean", "scale", "coef", "intercept"))
                selections = head_receipt["development_selection"]
                selected_lambda = head_receipt["selected_lambda"]
            else:
                require(not model_path.exists() and not receipt_path.exists(), "Incomplete head write; inspect the named artifact before resuming")
                best_score, best = -1., None
                selections = []
                for lam, candidate in old.ridge_models(x[tr], y[tr], w, classes, protocol["probe_grid"]):
                    require(all(np.isfinite(v).all() for v in candidate), "Nonfinite fitted ridge parameter")
                    dev_scores = scores_for(x[dv], candidate)
                    pred = np.asarray(classes)[dev_scores.argmax(axis=1)]
                    score = old.metrics(old.confusion(y[dv], pred, classes, dw))["macro_F1"]
                    selections.append(dict(split_seed=seed, model=name, lambda_=float(lam), dev_source_equal_macro_F1=float(score)))
                    if score > best_score + 1e-12:
                        best_score, best = score, (float(lam), candidate)
                selected_lambda, model = best
                np.savez_compressed(model_path, **dict(zip(("mean", "scale", "coef", "intercept"), model)), classes=np.asarray(classes))
                dump(receipt_path, dict(protocol_sha256=sha(lock_path), model_sha256=sha(model_path), selected_lambda=selected_lambda,
                                        development_selection=selections, n_train_cds=len(tr), n_train_sources=len(set(parents[tr])),
                                        n_dev_cds=len(dv), n_dev_sources=len(set(parents[dv])),
                                        operation="new_CPU_downstream_fit", numerical_check="all parameters and development scores finite"))
                fitted_now += 1
            selection_rows.extend(selections)
            residual = normal_equation_residual(x[tr], y[tr], w, classes, selected_lambda, model)
            numerical_rows.append(dict(split_seed=seed, model=name, selected_lambda=selected_lambda,
                                       relative_normal_equation_residual=residual,
                                       check="independent_einsum_gradient; no additional fit", status="PASS"))
            test_scores[name] = scores_for(x[te], model)
            predictions[name] = np.asarray(classes)[test_scores[name].argmax(axis=1)]
            saved[name] = predictions[name]
            for j, label in enumerate(classes):
                saved[f"{name}__score_{label}"] = test_scores[name][:, j]
            print(f"Completed split {seed}, {name}; frozen test evaluated once.", flush=True)
        saved.to_csv(out / f"test_predictions_seed{seed}.csv", index=False)
        np.savez_compressed(out / f"test_scores_seed{seed}.npz", row_id=saved.row_id.to_numpy(dtype=str),
                            classes=np.asarray(classes), gpt_scores=test_scores["ViNAS-GPT"],
                            fusion_scores=test_scores["ViNAS-BERT+GPT"],
                            projected_bert_control_scores=test_scores["ViNAS-BERT+projected-BERT"])
        train_hashes = set(frame.iloc[tr].input_sha256)
        train_dev_hashes = train_hashes | set(frame.iloc[dv].input_sha256)
        test_frame = frame.iloc[te]
        seen_train = test_frame.input_sha256.isin(train_hashes).to_numpy()
        seen_train_dev = test_frame.input_sha256.isin(train_dev_hashes).to_numpy()
        affected = set(parents[te][seen_train_dev])
        masks = {"original_source_split": np.ones(len(te), dtype=bool),
                 "exclude_training_seen_prefixes": ~seen_train,
                 "exclude_training_development_seen_prefixes": ~seen_train_dev,
                 "exclude_affected_test_sources": ~np.isin(parents[te], list(affected))}
        for subset, mask in masks.items():
            yy, pp = y[te][mask], parents[te][mask]
            subset_predictions = {name: pred[mask] for name, pred in predictions.items()}
            weights = old.source_weights(pp)
            values = {}
            draws = bootstrap_draws(yy, subset_predictions, pp, classes, old)
            for name, pred in subset_predictions.items():
                cm = old.confusion(yy, pred, classes, weights)
                metrics = old.metrics(cm)
                values[name] = metrics["macro_F1"]
                common = dict(split_seed=seed, subset=subset, model=name, n_cds=len(yy), n_sources=len(set(pp)),
                              operation="existing_prediction_reaggregation" if name in OLD_MODELS else "new_CPU_downstream_fit")
                for metric in ("macro_F1", "accuracy", "balanced_accuracy"):
                    metric_rows.append(dict(**common, metric="source_equal_" + metric, value=metrics[metric], unit="fraction",
                                            weighting="each source total weight1; fixed ten classes"))
                for j, label in enumerate(classes):
                    recall_rows.append(dict(**common, host_genus=label, recall=metrics["per_class_recall"][j],
                                            weighted_true_positive=cm[j, j], weighted_label_support=cm[j].sum(),
                                            n_label_cds=int((yy == label).sum()), n_label_sources=len(set(pp[yy == label]))))
                low, high = np.quantile(draws[name], [.025, .975])
                interval_rows.append(dict(**common, metric="source_equal_macro_F1", value=values[name], ci95_low=low, ci95_high=high,
                                          bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPS,
                                          bootstrap_unit="whole_parent_source", interval_scope="within_split_sample_uncertainty"))
            for first, second in CONTRASTS:
                low, high = np.quantile(draws[first] - draws[second], [.025, .975])
                pair_rows.append(dict(split_seed=seed, subset=subset, contrast=first + "_minus_" + second,
                                      metric="source_equal_macro_F1", delta=values[first] - values[second], unit="fraction",
                                      ci95_low=low, ci95_high=high, n_cds=len(yy), n_sources=len(set(pp)),
                                      bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPS,
                                      bootstrap_unit="paired_whole_parent_source"))
    pd.DataFrame(metric_rows).to_csv(out / "metrics_per_seed.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(out / "dev_selection.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(out / "within_split_intervals.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "paired_differences_per_seed.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(out / "recall_per_genus_seed.csv", index=False)
    pd.DataFrame(count_rows).to_csv(out / "split_counts.csv", index=False)
    pd.DataFrame(numerical_rows).to_csv(out / "NUMERICAL_QC.csv", index=False)
    write_summary(metric_rows, ["subset", "model", "metric"], "value", out / "summary_mean_sd.csv")
    write_summary(pair_rows, ["subset", "contrast", "metric"], "delta", out / "paired_difference_summary.csv")
    dump(out / "COMPLETE.json", dict(status="COMPLETE_RETROSPECTIVE_ANNOTATION_COMPARISON", split_seeds=list(SEEDS),
         total_new_head_families=9, head_families_fitted_this_invocation=fitted_now, ridge_grid_solutions_per_family=4,
         original_model_heads_refitted=0, new_encoder_calls=0, new_GPU_hours=0, ensemble_created=False,
         bootstrap_replicates=BOOTSTRAP_REPS, bootstrap_seed=BOOTSTRAP_SEED, wall_seconds=time.time() - start,
         python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
         protocol_sha256=sha(lock_path), script_sha256=sha(__file__),
         evidence_scope=identity["limits"]))
    print(pd.read_csv(out / "summary_mean_sd.csv").query(
        "subset == 'original_source_split' and metric == 'source_equal_macro_F1'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=str(PROJECT / "features/gpt_embeddings.npz"))
    parser.add_argument("--out", default=str(PROJECT / "evaluation"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        main(args)
