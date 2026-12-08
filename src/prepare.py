"""Data loading, auditing, deduplication, leakage removal, and stratified splitting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import DEFAULT_DATASET_DIR, OutputPaths
from src.text_utils import make_norm_key, preprocess_text, word_count


def _length_stats(values: list[int]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.int64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
    }


def _stratified_subset(
    indices: list[int],
    labels: list[int],
    max_rows: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Deterministically select a stratified subset of indices."""
    if max_rows >= len(indices):
        return indices, []
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
    idx_arr = np.asarray(indices)
    lbl_arr = np.asarray(labels)
    keep_pos, drop_pos = next(splitter.split(idx_arr, lbl_arr))
    keep_set = [int(idx_arr[p]) for p in sorted(keep_pos)]
    drop_set = [int(idx_arr[p]) for p in sorted(drop_pos)]
    return keep_set, drop_set


def run_prepare(
    output_paths: OutputPaths,
    seed: int = 42,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    val_fraction: float = 0.10,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    max_test_rows: int | None = None,
) -> dict[str, Any]:
    """Audit AG News dataset, remove leakage/conflicts/duplicates, and save split artifacts."""
    output_paths.ensure_dirs()

    manifest_path = dataset_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    ds = datasets.load_from_disk(str(dataset_dir))

    # Verify splits, columns, types, and row counts against manifest & dataset_info
    expected_splits = manifest["spec"]["splits"]
    actual_splits = list(ds.keys())
    if set(actual_splits) != set(expected_splits):
        raise ValueError(f"Split mismatch: expected {expected_splits}, got {actual_splits}")

    train_info_path = dataset_dir / "train" / "dataset_info.json"
    with train_info_path.open("r", encoding="utf-8") as f:
        dataset_info = json.load(f)

    label_feature = ds["train"].features["label"]
    label_names: list[str] = list(label_feature.names)
    num_classes = len(label_names)

    for split_name in expected_splits:
        split_ds = ds[split_name]
        if list(split_ds.column_names) != manifest["spec"]["columns"]:
            raise ValueError(
                f"Columns mismatch in {split_name}: expected {manifest['spec']['columns']}, got {split_ds.column_names}"
            )
        expected_rows = manifest["rows"][split_name]
        if len(split_ds) != expected_rows:
            raise ValueError(
                f"Row count mismatch in {split_name}: expected {expected_rows}, got {len(split_ds)}"
            )

    # Raw audit per split
    raw_audit: dict[str, Any] = {}
    norm_keys_by_split: dict[str, list[str]] = {}
    labels_by_split: dict[str, list[int]] = {}
    texts_by_split: dict[str, list[str]] = {}

    for split_name in expected_splits:
        split_ds = ds[split_name]
        texts = list(split_ds["text"])
        labels = [int(x) for x in split_ds["label"]]
        texts_by_split[split_name] = texts
        labels_by_split[split_name] = labels

        empty_count = sum(1 for t in texts if not isinstance(t, str) or not t.strip())
        oov_labels = sum(1 for y in labels if y < 0 or y >= num_classes)
        class_counts = Counter(labels)
        char_lens = [len(t) for t in texts]
        word_lens = [word_count(t) for t in texts]
        clean_word_lens = [word_count(preprocess_text(t)) for t in texts]
        norm_keys = [make_norm_key(t) for t in texts]
        norm_keys_by_split[split_name] = norm_keys

        raw_audit[split_name] = {
            "num_rows": len(texts),
            "empty_text_count": empty_count,
            "oov_label_count": oov_labels,
            "class_support": {label_names[i]: int(class_counts.get(i, 0)) for i in range(num_classes)},
            "char_length_stats": _length_stats(char_lens),
            "raw_word_length_stats": _length_stats(word_lens),
            "cleaned_word_length_stats": _length_stats(clean_word_lens),
            "unique_norm_keys": len(set(norm_keys)),
            "sample_examples": [
                {
                    "row_index": i,
                    "label_id": labels[i],
                    "label": label_names[labels[i]],
                    "text_preview": texts[i][:220],
                }
                for i in range(min(5, len(texts)))
            ],
        }

    # Build lookup structures for overlap, conflicts, and duplicates
    train_key_groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (k, y) in enumerate(zip(norm_keys_by_split["train"], labels_by_split["train"])):
        train_key_groups[k].append((idx, y))

    test_key_groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, (k, y) in enumerate(zip(norm_keys_by_split["test"], labels_by_split["test"])):
        test_key_groups[k].append((idx, y))

    overlap_keys = sorted(set(train_key_groups.keys()) & set(test_key_groups.keys()))
    overlap_examples = []
    for k in overlap_keys:
        tr_entries = train_key_groups[k]
        te_entries = test_key_groups[k]
        overlap_examples.append(
            {
                "norm_key_preview": k[:160],
                "train_rows": [{"row_index": r, "label": label_names[y]} for r, y in tr_entries],
                "test_rows": [{"row_index": r, "label": label_names[y]} for r, y in te_entries],
            }
        )

    # Identify conflicting groups in train (excluding overlap keys or overall)
    conflicting_keys_all = {
        k for k, entries in train_key_groups.items() if len({y for _, y in entries}) > 1
    }
    conflicting_keys_non_overlap = {k for k in conflicting_keys_all if k not in set(overlap_keys)}

    # Decide role/reason for every train row
    train_reasons: dict[int, str] = {}
    kept_train_candidates: list[int] = []
    seen_clean_keys: set[str] = set()

    overlap_key_set = set(overlap_keys)
    removed_counts = Counter()

    for idx, (k, y) in enumerate(zip(norm_keys_by_split["train"], labels_by_split["train"])):
        if k in overlap_key_set:
            train_reasons[idx] = "test_overlap"
            removed_counts["test_overlap"] += 1
        elif k in conflicting_keys_non_overlap:
            train_reasons[idx] = "conflicting_label_group"
            removed_counts["conflicting_label_group"] += 1
        elif k in seen_clean_keys:
            train_reasons[idx] = "duplicate_in_train"
            removed_counts["duplicate_in_train"] += 1
        else:
            seen_clean_keys.add(k)
            kept_train_candidates.append(idx)

    # Stratified train / validation split
    candidate_labels = [labels_by_split["train"][i] for i in kept_train_candidates]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    cand_arr = np.asarray(kept_train_candidates)
    cand_lbl_arr = np.asarray(candidate_labels)
    tr_pos, val_pos = next(splitter.split(cand_arr, cand_lbl_arr))

    train_indices = sorted(int(cand_arr[p]) for p in tr_pos)
    val_indices = sorted(int(cand_arr[p]) for p in val_pos)
    test_indices = list(range(len(texts_by_split["test"])))

    # Optional deterministic smoke subsetting inside each split
    is_subset = any(v is not None for v in (max_train_rows, max_val_rows, max_test_rows))
    if max_train_rows is not None:
        train_indices, dropped_tr = _stratified_subset(
            train_indices, [labels_by_split["train"][i] for i in train_indices], max_train_rows, seed
        )
        for i in dropped_tr:
            train_reasons[i] = "smoke_subset_excluded"
            removed_counts["smoke_subset_excluded_train"] += 1

    if max_val_rows is not None:
        val_indices, dropped_val = _stratified_subset(
            val_indices, [labels_by_split["train"][i] for i in val_indices], max_val_rows, seed
        )
        for i in dropped_val:
            train_reasons[i] = "smoke_subset_excluded"
            removed_counts["smoke_subset_excluded_val"] += 1

    test_reasons: dict[int, str] = {}
    if max_test_rows is not None:
        test_indices, dropped_te = _stratified_subset(
            test_indices, [labels_by_split["test"][i] for i in test_indices], max_test_rows, seed
        )
        for i in dropped_te:
            test_reasons[i] = "smoke_subset_excluded"
            removed_counts["smoke_subset_excluded_test"] += 1

    train_set = set(train_indices)
    val_set = set(val_indices)
    test_set = set(test_indices)

    # Verify all 4 classes appear in each split
    final_split_indices = {"train": train_indices, "validation": val_indices, "test": test_indices}
    final_split_stats: dict[str, Any] = {}
    for role_name, idxs in final_split_indices.items():
        src_split = "test" if role_name == "test" else "train"
        lbls = [labels_by_split[src_split][i] for i in idxs]
        counts = Counter(lbls)
        missing = [label_names[c] for c in range(num_classes) if counts.get(c, 0) == 0]
        if missing:
            raise ValueError(f"Split '{role_name}' is missing classes: {missing}")
        raw_w = [word_count(texts_by_split[src_split][i]) for i in idxs]
        clean_w = [word_count(preprocess_text(texts_by_split[src_split][i])) for i in idxs]
        final_split_stats[role_name] = {
            "num_rows": len(idxs),
            "class_support": {label_names[c]: int(counts[c]) for c in range(num_classes)},
            "raw_word_length_stats": _length_stats(raw_w),
            "cleaned_word_length_stats": _length_stats(clean_w),
        }

    # Write assignments.jsonl and compute deterministic split_id hash
    hasher = hashlib.sha256()
    assignments_records: list[dict[str, Any]] = []

    for row_idx in range(len(texts_by_split["train"])):
        y = labels_by_split["train"][row_idx]
        ex_id = f"train:{row_idx}"
        if row_idx in train_set:
            rec = {
                "source_split": "train",
                "row_index": row_idx,
                "example_id": ex_id,
                "role": "train",
                "label_id": y,
                "label": label_names[y],
            }
        elif row_idx in val_set:
            rec = {
                "source_split": "train",
                "row_index": row_idx,
                "example_id": ex_id,
                "role": "validation",
                "label_id": y,
                "label": label_names[y],
            }
        else:
            rec = {
                "source_split": "train",
                "row_index": row_idx,
                "example_id": ex_id,
                "role": "excluded",
                "reason": train_reasons[row_idx],
                "label_id": y,
                "label": label_names[y],
            }
        assignments_records.append(rec)

    for row_idx in range(len(texts_by_split["test"])):
        y = labels_by_split["test"][row_idx]
        ex_id = f"test:{row_idx}"
        if row_idx in test_set:
            rec = {
                "source_split": "test",
                "row_index": row_idx,
                "example_id": ex_id,
                "role": "test",
                "label_id": y,
                "label": label_names[y],
            }
        else:
            rec = {
                "source_split": "test",
                "row_index": row_idx,
                "example_id": ex_id,
                "role": "excluded",
                "reason": test_reasons[row_idx],
                "label_id": y,
                "label": label_names[y],
            }
        assignments_records.append(rec)

    with output_paths.assignments_path.open("w", encoding="utf-8") as f:
        for rec in assignments_records:
            line = json.dumps(rec, ensure_ascii=False)
            hasher.update(line.encode("utf-8"))
            f.write(line + "\n")

    split_id = hasher.hexdigest()[:16]

    split_metadata = {
        "split_id": split_id,
        "seed": seed,
        "val_fraction": val_fraction,
        "is_subset": is_subset,
        "subset_config": {
            "max_train_rows": max_train_rows,
            "max_val_rows": max_val_rows,
            "max_test_rows": max_test_rows,
        },
        "dataset_repo": manifest["spec"]["repo"],
        "dataset_revision": manifest["revision"],
        "label_names": label_names,
        "counts": {k: v["num_rows"] for k, v in final_split_stats.items()},
    }
    with output_paths.split_meta_path.open("w", encoding="utf-8") as f:
        json.dump(split_metadata, f, indent=2, ensure_ascii=False)

    audit_payload = {
        "source": {
            "repo": manifest["spec"]["repo"],
            "config": dataset_info.get("config_name", "default"),
            "revision": manifest["revision"],
            "downloaded_at_utc": manifest["downloaded_at_utc"],
            "schema": {
                "text": "string",
                "label": "ClassLabel",
                "label_names": label_names,
            },
        },
        "split_id": split_id,
        "seed": seed,
        "val_fraction": val_fraction,
        "is_subset": is_subset,
        "subset_config": split_metadata["subset_config"],
        "raw_splits": raw_audit,
        "leakage_and_duplicates": {
            "normalization_rule": "Unicode NFKC + casefold + whitespace collapse",
            "train_test_overlap_key_count": len(overlap_keys),
            "train_test_overlap_train_row_count": int(removed_counts["test_overlap"]),
            "train_test_overlap_examples": overlap_examples,
            "train_conflicting_group_count": len(conflicting_keys_all),
            "train_conflicting_row_count": int(removed_counts["conflicting_label_group"]),
            "train_duplicate_removed_count": int(removed_counts["duplicate_in_train"]),
            "filtering_rules": [
                "Keep official test split untouched as final evaluation set (unless capped for smoke run).",
                "Remove any train row whose normalized key matches a test row (reason=test_overlap).",
                "Remove all rows in train belonging to a normalized key with >1 distinct label (reason=conflicting_label_group).",
                "For non-conflicting identical normalized keys in train, keep the row with smallest row_index and drop later copies (reason=duplicate_in_train).",
                f"Stratified split {val_fraction:.0%} of remaining clean train rows as validation with seed={seed}.",
            ],
            "removed_counts": dict(removed_counts),
        },
        "final_splits": final_split_stats,
    }

    with output_paths.data_audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)

    return audit_payload


def load_assignments(output_paths: OutputPaths) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load split metadata and assignments grouped by role."""
    if not output_paths.assignments_path.exists() or not output_paths.split_meta_path.exists():
        raise FileNotFoundError(
            f"Split artifacts not found in {output_paths.splits_dir}. Run `prepare` first."
        )
    with output_paths.split_meta_path.open("r", encoding="utf-8") as f:
        split_meta = json.load(f)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hasher = hashlib.sha256()
    with output_paths.assignments_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\n")
            hasher.update(stripped.encode("utf-8"))
            rec = json.loads(stripped)
            grouped[rec["role"]].append(rec)

    actual_split_id = hasher.hexdigest()[:16]
    if actual_split_id != split_meta["split_id"]:
        raise ValueError(
            f"assignments.jsonl checksum mismatch: expected {split_meta['split_id']}, got {actual_split_id}"
        )
    return dict(grouped), split_meta
