"""Final locked evaluation on test split, length-bucket breakdown, and error audit."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import datasets
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import DEFAULT_DATASET_DIR, OutputPaths
from src.modeling import predict_with_scores
from src.prepare import load_assignments
from src.text_utils import preprocess_text, word_count
from src.train import _load_texts_and_labels


def _compute_metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    labels_idx = list(range(len(label_names)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels_idx, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for name in label_names:
        stats = report[name]
        per_class[name] = {
            "precision": round(float(stats["precision"]), 6),
            "recall": round(float(stats["recall"]), 6),
            "f1": round(float(stats["f1-score"]), 6),
            "support": int(stats["support"]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.where(row_sums == 0, 1, row_sums))

    confused_pairs = []
    for i, true_name in enumerate(label_names):
        true_support = int(row_sums[i, 0])
        for j, pred_name in enumerate(label_names):
            if i == j:
                continue
            cnt = int(cm[i, j])
            confused_pairs.append(
                {
                    "true_label": true_name,
                    "pred_label": pred_name,
                    "count": cnt,
                    "true_support": true_support,
                    "row_error_rate": round(float(cnt / true_support) if true_support else 0.0, 6),
                }
            )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    # Undirected pair totals (A <-> B)
    undirected_map: dict[tuple[str, str], dict[str, Any]] = {}
    for i in range(len(label_names)):
        for j in range(i + 1, len(label_names)):
            a, b = label_names[i], label_names[j]
            ab = int(cm[i, j])
            ba = int(cm[j, i])
            pair_support = int(row_sums[i, 0] + row_sums[j, 0])
            undirected_map[(a, b)] = {
                "pair": f"{a} <-> {b}",
                "topic_a": a,
                "topic_b": b,
                "a_as_b": ab,
                "b_as_a": ba,
                "total_confusions": ab + ba,
                "combined_support": pair_support,
                "pair_confusion_rate": round(float((ab + ba) / pair_support) if pair_support else 0.0, 6),
            }
    undirected_pairs = sorted(undirected_map.values(), key=lambda x: x["total_confusions"], reverse=True)

    return {
        "num_examples": int(len(y_true)),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(acc, 6),
        "per_class": per_class,
        "confusion_matrix_counts": cm.tolist(),
        "confusion_matrix_row_normalized": [[round(float(v), 6) for v in row] for row in cm_norm],
        "top_directed_confusions": confused_pairs[:6],
        "top_undirected_confused_pairs": undirected_pairs,
    }


def _assign_bucket(w_count: int, q1: int, q2: int) -> str:
    if w_count <= q1:
        return f"short (<= {q1} words)"
    if w_count <= q2:
        return f"medium ({q1 + 1}-{q2} words)"
    return f"long (> {q2} words)"


def _select_inspection_examples(
    records: list[dict[str, Any]],
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    label_names: list[str],
    top_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically pick representative errors & correct predictions from top confused pairs."""
    selection_rule = (
        "For the top 2 undirected confused topic pairs, deterministically select: "
        "(1) top high-margin error in each direction, (2) 1 borderline-margin error, and "
        "(3) 1 high-margin correct prediction from each topic in the pair."
    )
    inspected: list[dict[str, Any]] = []

    for pair_info in top_pairs[:2]:
        a = pair_info["topic_a"]
        b = pair_info["topic_b"]
        a_id = label_names.index(a)
        b_id = label_names.index(b)

        # Errors A -> B and B -> A
        for t_id, p_id, direction in ((a_id, b_id, f"{a} -> {b}"), (b_id, a_id, f"{b} -> {a}")):
            idxs = [i for i in range(len(y_true)) if y_true[i] == t_id and y_pred[i] == p_id]
            if idxs:
                # Sort by margin confidence (pred_score - true_score) descending
                idxs.sort(key=lambda i: float(scores[i, p_id] - scores[i, t_id]), reverse=True)
                chosen_indices = [idxs[0]]
                if len(idxs) > 2:
                    chosen_indices.append(idxs[-1])  # borderline error
                for ci in chosen_indices:
                    margin_gap = float(scores[ci, p_id] - scores[ci, t_id])
                    inspected.append(
                        {
                            "pair": pair_info["pair"],
                            "case_type": "error_high_confidence" if ci == idxs[0] else "error_borderline",
                            "direction": direction,
                            "example_id": records[ci]["example_id"],
                            "true_label": label_names[int(y_true[ci])],
                            "pred_label": label_names[int(y_pred[ci])],
                            "margin_or_score_gap": round(margin_gap, 4),
                            "scores": {label_names[k]: round(float(scores[ci, k]), 4) for k in range(len(label_names))},
                            "text_cleaned": preprocess_text(texts[ci]),
                        }
                    )

        # Correct examples for A and B
        for c_id, c_name in ((a_id, a), (b_id, b)):
            c_idxs = [i for i in range(len(y_true)) if y_true[i] == c_id and y_pred[i] == c_id]
            if c_idxs:
                c_idxs.sort(key=lambda i: float(scores[i, c_id]), reverse=True)
                ci = c_idxs[0]
                inspected.append(
                    {
                        "pair": pair_info["pair"],
                        "case_type": "correct_representative",
                        "direction": f"{c_name} -> {c_name}",
                        "example_id": records[ci]["example_id"],
                        "true_label": c_name,
                        "pred_label": c_name,
                        "scores": {label_names[k]: round(float(scores[ci, k]), 4) for k in range(len(label_names))},
                        "text_cleaned": preprocess_text(texts[ci]),
                    }
                )

    return {"selection_rule": selection_rule, "examples": inspected}


def run_evaluate(
    output_paths: OutputPaths,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Evaluate locked baseline and selected models on the final test split."""
    output_paths.ensure_dirs()
    if not output_paths.effective_config_path.exists():
        raise FileNotFoundError(
            f"Missing {output_paths.effective_config_path}. Run `train` before `evaluate`."
        )

    with output_paths.effective_config_path.open("r", encoding="utf-8") as f:
        effective_cfg = json.load(f)
    with output_paths.selection_json.open("r", encoding="utf-8") as f:
        selection_meta = json.load(f)
    with output_paths.model_meta_path.open("r", encoding="utf-8") as f:
        model_meta = json.load(f)

    grouped, split_meta = load_assignments(output_paths)
    if split_meta["split_id"] != effective_cfg["split_id"]:
        raise ValueError(
            f"Split mismatch: assignments={split_meta['split_id']} vs effective_config={effective_cfg['split_id']}"
        )

    label_names: list[str] = split_meta["label_names"]
    ds = datasets.load_from_disk(str(dataset_dir))

    # Compute length bucket boundaries from train split cleaned word counts
    train_texts, _ = _load_texts_and_labels(ds, grouped["train"])
    train_word_counts = np.asarray([word_count(preprocess_text(t)) for t in train_texts], dtype=np.int64)
    q1 = int(np.percentile(train_word_counts, 33.3333))
    q2 = int(np.percentile(train_word_counts, 66.6667))
    if q2 <= q1:
        q2 = q1 + 1

    bucket_names = [
        f"short (<= {q1} words)",
        f"medium ({q1 + 1}-{q2} words)",
        f"long (> {q2} words)",
    ]

    test_records = grouped["test"]
    test_texts, y_test = _load_texts_and_labels(ds, test_records)
    test_word_counts = [word_count(preprocess_text(t)) for t in test_texts]
    test_buckets = [_assign_bucket(wc, q1, q2) for wc in test_word_counts]

    baseline_pipe = joblib.load(output_paths.baseline_model_path)
    selected_pipe = joblib.load(output_paths.selected_model_path)

    models_to_eval = [
        ("baseline", effective_cfg["baseline_experiment"], baseline_pipe),
        ("selected", effective_cfg["selected_experiment"], selected_pipe),
    ]

    eval_results: dict[str, Any] = {}
    eval_jsonl_rows: list[dict[str, Any]] = []
    selected_preds_cache = None

    for model_role, exp_id, pipe in models_to_eval:
        pred_ids, scores, score_type = predict_with_scores(pipe, test_texts, label_names)
        overall = _compute_metrics_dict(y_test, pred_ids, label_names)

        # Length bucket breakdown
        bucket_metrics: dict[str, Any] = {}
        for b_name in bucket_names:
            b_idx = [i for i, bn in enumerate(test_buckets) if bn == b_name]
            if not b_idx:
                bucket_metrics[b_name] = {
                    "count": 0,
                    "macro_f1": None,
                    "accuracy": None,
                    "note": "zero_support_group",
                }
            else:
                yt_b = y_test[b_idx]
                yp_b = pred_ids[b_idx]
                present_labels = sorted(set(int(x) for x in yt_b))
                bucket_metrics[b_name] = {
                    "count": len(b_idx),
                    "macro_f1": round(
                        float(f1_score(yt_b, yp_b, labels=present_labels, average="macro", zero_division=0)),
                        6,
                    ),
                    "accuracy": round(float(accuracy_score(yt_b, yp_b)), 6),
                }

        eval_results[model_role] = {
            "experiment_id": exp_id,
            "score_type": score_type,
            "overall": overall,
            "length_buckets": bucket_metrics,
        }

        if model_role == "selected":
            selected_preds_cache = (pred_ids, scores)

        for i, rec in enumerate(test_records):
            t_id = int(y_test[i])
            p_id = int(pred_ids[i])
            eval_jsonl_rows.append(
                {
                    "example_id": rec["example_id"],
                    "model": exp_id,
                    "model_role": model_role,
                    "split": "test",
                    "target_id": t_id,
                    "target_label": label_names[t_id],
                    "pred_id": p_id,
                    "pred_label": label_names[p_id],
                    "correct": bool(t_id == p_id),
                    "score_type": score_type,
                    "scores": {label_names[k]: round(float(scores[i, k]), 6) for k in range(len(label_names))},
                    "word_count": test_word_counts[i],
                    "length_bucket": test_buckets[i],
                }
            )

    with output_paths.eval_predictions_path.open("w", encoding="utf-8") as f:
        for row in eval_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Verify recomputability directly from saved evaluation.jsonl
    recomputed_check: dict[str, Any] = {}
    loaded_by_role: dict[str, list[dict[str, Any]]] = {"baseline": [], "selected": []}
    with output_paths.eval_predictions_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            loaded_by_role[r["model_role"]].append(r)

    for role_name, rows in loaded_by_role.items():
        yt = np.asarray([r["target_id"] for r in rows], dtype=np.int64)
        yp = np.asarray([r["pred_id"] for r in rows], dtype=np.int64)
        re_f1 = round(float(f1_score(yt, yp, average="macro", zero_division=0)), 6)
        re_acc = round(float(accuracy_score(yt, yp)), 6)
        assert abs(re_f1 - eval_results[role_name]["overall"]["macro_f1"]) < 1e-6
        assert abs(re_acc - eval_results[role_name]["overall"]["accuracy"]) < 1e-6
        recomputed_check[role_name] = {"macro_f1": re_f1, "accuracy": re_acc, "verified": True}

    sel_pred_ids, sel_scores = selected_preds_cache
    inspection = _select_inspection_examples(
        records=test_records,
        texts=test_texts,
        y_true=y_test,
        y_pred=sel_pred_ids,
        scores=sel_scores,
        label_names=label_names,
        top_pairs=eval_results["selected"]["overall"]["top_undirected_confused_pairs"],
    )

    delta_macro_f1 = round(
        eval_results["selected"]["overall"]["macro_f1"] - eval_results["baseline"]["overall"]["macro_f1"],
        6,
    )
    delta_acc = round(
        eval_results["selected"]["overall"]["accuracy"] - eval_results["baseline"]["overall"]["accuracy"],
        6,
    )

    final_payload = {
        "split": "test",
        "split_id": split_meta["split_id"],
        "seed": split_meta["seed"],
        "is_subset": split_meta["is_subset"],
        "test_size": len(test_records),
        "label_names": label_names,
        "rounding_and_units": {
            "metrics_precision": "6 decimal places (0.0 to 1.0 proportion scale)",
            "length_unit": "whitespace-delimited words after text preprocessing",
            "score_definitions": {
                "baseline": model_meta["baseline_model"]["score_description"],
                "selected": model_meta["selected_model"]["score_description"],
            },
        },
        "validation_summary": {
            "split": "validation",
            "validation_size": split_meta["counts"]["validation"],
            "baseline": selection_meta["baseline"],
            "selected": selection_meta["selected"],
        },
        "length_bucket_definition": {
            "source_split": "train",
            "train_count": len(train_texts),
            "tertile_cutoffs_words": {"p33_3": q1, "p66_7": q2},
            "buckets": bucket_names,
            "test_bucket_counts": dict(Counter(test_buckets)),
        },
        "test_evaluation": {
            "baseline": eval_results["baseline"],
            "selected": eval_results["selected"],
            "comparison": {
                "macro_f1_delta": delta_macro_f1,
                "accuracy_delta": delta_acc,
                "selected_beats_baseline": delta_macro_f1 > 0,
            },
        },
        "recomputation_verification": recomputed_check,
        "error_inspection": inspection,
    }

    with output_paths.final_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)

    return final_payload
