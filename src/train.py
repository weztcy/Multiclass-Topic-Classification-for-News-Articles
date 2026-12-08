"""Training, hyperparameter validation, model selection, and artifact saving."""

from __future__ import annotations

import csv
import json
import platform
import time
import warnings
from pathlib import Path
from typing import Any

import datasets
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import DEFAULT_DATASET_DIR, OutputPaths
from src.modeling import build_baseline_pipeline, build_svm_pipeline, predict_with_scores
from src.prepare import load_assignments


def _load_texts_and_labels(
    ds: datasets.DatasetDict,
    records: list[dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for rec in records:
        by_split[rec["source_split"]].append(rec)

    ordered_texts: list[str] = []
    ordered_labels: list[int] = []
    # Preserve assignment order deterministically
    text_cache: dict[str, list[str]] = {}
    for src_split, items in by_split.items():
        if items:
            indices = [int(item["row_index"]) for item in items]
            subset = ds[src_split].select(indices)
            text_cache[src_split] = list(subset["text"])

    split_pos = {"train": 0, "test": 0}
    for rec in records:
        s = rec["source_split"]
        idx_in_cache = split_pos[s]
        split_pos[s] += 1
        ordered_texts.append(text_cache[s][idx_in_cache])
        ordered_labels.append(int(rec["label_id"]))

    return ordered_texts, np.asarray(ordered_labels, dtype=np.int64)


def _extract_vocab_size(pipeline: Any) -> int:
    features = pipeline.named_steps["features"]
    if hasattr(features, "vocabulary_"):
        return len(features.vocabulary_)
    if hasattr(features, "transformer_list"):
        total = 0
        for _, vec in features.transformer_list:
            if hasattr(vec, "vocabulary_"):
                total += len(vec.vocabulary_)
        return total
    return 0


def run_train(
    output_paths: OutputPaths,
    seed: int = 42,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Train baseline and candidate SVM models, evaluate on validation, and lock selected model."""
    output_paths.ensure_dirs()
    grouped, split_meta = load_assignments(output_paths)
    label_names: list[str] = split_meta["label_names"]

    ds = datasets.load_from_disk(str(dataset_dir))
    train_records = grouped["train"]
    val_records = grouped["validation"]

    train_texts, y_train = _load_texts_and_labels(ds, train_records)
    val_texts, y_val = _load_texts_and_labels(ds, val_records)

    # Verify all classes present
    for name, y_arr in (("train", y_train), ("validation", y_val)):
        unique_classes = set(int(x) for x in np.unique(y_arr))
        if len(unique_classes) != len(label_names):
            raise ValueError(f"Split {name} missing classes: found {unique_classes}")

    is_small = len(train_texts) < 2000
    word_min_df = 1 if is_small else 2
    char_min_df = 1 if is_small else 5
    word_max_features = 250_000
    char_max_features = 250_000

    candidates: list[dict[str, Any]] = [
        {
            "experiment_id": "baseline_mnb_word_1_2",
            "model_family": "MultinomialNB",
            "feature_mode": "word_1_2",
            "params": {"alpha": 1.0, "word_min_df": word_min_df, "word_max_features": word_max_features},
            "is_baseline": True,
            "builder": lambda: build_baseline_pipeline(
                alpha=1.0, word_min_df=word_min_df, word_max_features=word_max_features
            ),
        }
    ]

    for feature_mode in ("word_1_2", "word_1_2_char_wb_3_5"):
        for c_val in (0.5, 1.0, 2.0):
            candidates.append(
                {
                    "experiment_id": f"linearsvc_{feature_mode}_C{c_val}",
                    "model_family": "LinearSVC",
                    "feature_mode": feature_mode,
                    "params": {
                        "C": c_val,
                        "word_min_df": word_min_df,
                        "char_min_df": char_min_df if "char" in feature_mode else None,
                        "word_max_features": word_max_features,
                        "char_max_features": char_max_features if "char" in feature_mode else None,
                        "max_iter": 3000,
                    },
                    "is_baseline": False,
                    "builder": (lambda fm=feature_mode, cv=c_val: build_svm_pipeline(
                        feature_mode=fm,
                        c_value=cv,
                        seed=seed,
                        word_min_df=word_min_df,
                        char_min_df=char_min_df,
                        word_max_features=word_max_features,
                        char_max_features=char_max_features,
                    )),
                }
            )

    experiment_rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Any] = {}

    for spec in candidates:
        pipeline = spec["builder"]()
        caught_warnings: list[str] = []
        status = "ok"
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always")
                pipeline.fit(train_texts, y_train)
                for w in w_list:
                    caught_warnings.append(f"{w.category.__name__}: {w.message}")
        except Exception as exc:  # noqa: BLE001
            status = f"failed: {exc}"
        fit_sec = time.perf_counter() - t0

        if status == "ok":
            t_inf0 = time.perf_counter()
            val_preds, val_scores, score_type = predict_with_scores(pipeline, val_texts, label_names)
            infer_sec = time.perf_counter() - t_inf0
            infer_ms_per_1k = (infer_sec / max(1, len(val_texts))) * 1000.0 * 1000.0

            val_macro_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
            val_acc = float(accuracy_score(y_val, val_preds))
            per_class_f1 = f1_score(y_val, val_preds, average=None, labels=list(range(len(label_names))), zero_division=0)
            vocab_size = _extract_vocab_size(pipeline)
            trained_pipelines[spec["experiment_id"]] = (pipeline, score_type)
        else:
            infer_sec = 0.0
            infer_ms_per_1k = float("inf")
            val_macro_f1 = -1.0
            val_acc = -1.0
            per_class_f1 = [0.0] * len(label_names)
            score_type = "none"
            vocab_size = 0

        if caught_warnings and status == "ok":
            status = "ok_with_warnings"

        row = {
            "experiment_id": spec["experiment_id"],
            "model_family": spec["model_family"],
            "feature_mode": spec["feature_mode"],
            "is_baseline": spec["is_baseline"],
            "params_json": json.dumps(spec["params"], sort_keys=True),
            "train_count": len(train_texts),
            "val_count": len(val_texts),
            "vocab_size": vocab_size,
            "seed": seed,
            "fit_duration_sec": round(fit_sec, 4),
            "val_infer_sec": round(infer_sec, 4),
            "infer_ms_per_1k": round(infer_ms_per_1k, 2),
            "val_macro_f1": round(val_macro_f1, 6),
            "val_accuracy": round(val_acc, 6),
            "val_f1_world": round(float(per_class_f1[0]), 6),
            "val_f1_sports": round(float(per_class_f1[1]), 6),
            "val_f1_business": round(float(per_class_f1[2]), 6),
            "val_f1_scitech": round(float(per_class_f1[3]), 6),
            "score_type": score_type,
            "status": status,
            "warnings": " | ".join(caught_warnings) if caught_warnings else "",
        }
        experiment_rows.append(row)

    # Save experiments.csv
    fieldnames = list(experiment_rows[0].keys())
    with output_paths.experiments_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiment_rows)

    # Select best model among successful experiments by highest val_macro_f1, tie-break by lowest infer_ms_per_1k
    valid_rows = [r for r in experiment_rows if r["status"].startswith("ok")]
    if not valid_rows:
        raise RuntimeError("All training experiments failed; see experiments.csv")

    # Tie-breaker within 1e-6 macro_f1 prefers lower inference latency
    best_row = max(
        valid_rows,
        key=lambda r: (round(r["val_macro_f1"], 6), -r["infer_ms_per_1k"]),
    )
    baseline_row = next(r for r in experiment_rows if r["is_baseline"])

    selected_id = best_row["experiment_id"]
    baseline_id = baseline_row["experiment_id"]

    joblib.dump(trained_pipelines[baseline_id][0], output_paths.baseline_model_path, compress=3)
    joblib.dump(trained_pipelines[selected_id][0], output_paths.selected_model_path, compress=3)

    selection_payload = {
        "selection_criterion": "highest validation macro_f1 (tie-breaker: lowest inference ms per 1k samples)",
        "split_id": split_meta["split_id"],
        "seed": seed,
        "baseline": baseline_row,
        "selected": best_row,
        "val_macro_f1_delta_over_baseline": round(best_row["val_macro_f1"] - baseline_row["val_macro_f1"], 6),
        "val_accuracy_delta_over_baseline": round(best_row["val_accuracy"] - baseline_row["val_accuracy"], 6),
        "rationale": (
            f"Selected '{selected_id}' ({best_row['model_family']}, {best_row['feature_mode']}) "
            f"with validation macro-F1={best_row['val_macro_f1']:.4f} and accuracy={best_row['val_accuracy']:.4f}, "
            f"outperforming baseline '{baseline_id}' (macro-F1={baseline_row['val_macro_f1']:.4f}) by "
            f"{best_row['val_macro_f1'] - baseline_row['val_macro_f1']:+.4f}."
        ),
    }
    with output_paths.selection_json.open("w", encoding="utf-8") as f:
        json.dump(selection_payload, f, indent=2, ensure_ascii=False)

    model_metadata = {
        "label_names": label_names,
        "label_to_id": {name: i for i, name in enumerate(label_names)},
        "id_to_label": {str(i): name for i, name in enumerate(label_names)},
        "baseline_model": {
            "experiment_id": baseline_id,
            "path": str(output_paths.baseline_model_path),
            "score_type": trained_pipelines[baseline_id][1],
            "score_description": "Multinomial Naive Bayes posterior class probabilities (predict_proba, summing to 1.0).",
            "params": json.loads(baseline_row["params_json"]),
        },
        "selected_model": {
            "experiment_id": selected_id,
            "path": str(output_paths.selected_model_path),
            "score_type": trained_pipelines[selected_id][1],
            "score_description": (
                "Uncalibrated LinearSVC one-vs-rest decision margins (decision_function). "
                "Higher margin indicates greater distance on the positive side of the class hyperplane; "
                "values are not probabilities."
                if trained_pipelines[selected_id][1] == "svm_decision_margin"
                else "Multinomial Naive Bayes posterior class probabilities."
            ),
            "params": json.loads(best_row["params_json"]),
        },
        "preprocessing": {
            "steps": [
                "Unicode NFKC normalization",
                "Decode broken numeric entities (e.g., #39; -> ', #36; -> $)",
                "html.unescape",
                "Strip HTML markup tags while preserving bracketed tickers",
                "Convert \\$ -> $ and remaining \\ -> space",
                "Collapse repeated whitespace",
            ]
        },
    }
    with output_paths.model_meta_path.open("w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2, ensure_ascii=False)

    effective_config = {
        "dataset_repo": split_meta["dataset_repo"],
        "dataset_revision": split_meta["dataset_revision"],
        "split_id": split_meta["split_id"],
        "is_subset": split_meta["is_subset"],
        "subset_config": split_meta["subset_config"],
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": "CPU",
        "label_names": label_names,
        "baseline_experiment": baseline_id,
        "selected_experiment": selected_id,
        "preprocessing": model_metadata["preprocessing"],
        "decoding": {
            "rule": "argmax over class scores (probabilities for baseline, decision margins for LinearSVC)",
            "thresholds": None,
        },
    }
    with output_paths.effective_config_path.open("w", encoding="utf-8") as f:
        json.dump(effective_config, f, indent=2, ensure_ascii=False)

    return selection_payload
