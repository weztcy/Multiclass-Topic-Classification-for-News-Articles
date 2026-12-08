"""Standalone inference from saved model artifacts with strict JSONL validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from src.config import PROJECT_ROOT, OutputPaths
from src.modeling import predict_with_scores


class InferenceValidationError(ValueError):
    """Raised when an inference input line is malformed or empty, with line number and reason."""


def validate_and_parse_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """Parse and validate JSONL input records, reporting line numbers and causes on failure."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL file not found: {input_path}")

    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise InferenceValidationError(
                    f"Line {line_num}: empty line is not valid JSONL input; expected JSON object with non-empty 'text'."
                )
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InferenceValidationError(
                    f"Line {line_num}: invalid JSON syntax ({exc.msg})."
                ) from exc

            if not isinstance(obj, dict):
                raise InferenceValidationError(
                    f"Line {line_num}: expected a JSON object, got {type(obj).__name__}."
                )
            if "text" not in obj:
                raise InferenceValidationError(
                    f"Line {line_num}: missing required field 'text'."
                )
            text_val = obj["text"]
            if not isinstance(text_val, str):
                raise InferenceValidationError(
                    f"Line {line_num}: field 'text' must be a string, got {type(text_val).__name__}."
                )
            if not text_val.strip():
                raise InferenceValidationError(
                    f"Line {line_num}: field 'text' is empty or whitespace-only."
                )
            records.append(obj)

    if not records:
        raise InferenceValidationError(f"Input file {input_path} contains 0 records.")
    return records


def predict_texts(
    texts: list[str],
    output_paths: OutputPaths,
    model_choice: str = "selected",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run saved pipeline inference on validated texts."""
    if model_choice not in ("selected", "baseline"):
        raise ValueError(f"model_choice must be 'selected' or 'baseline', got {model_choice!r}")

    if not output_paths.model_meta_path.exists():
        raise FileNotFoundError(
            f"Missing model metadata at {output_paths.model_meta_path}. Run `train` first."
        )

    with output_paths.model_meta_path.open("r", encoding="utf-8") as f:
        model_meta = json.load(f)

    label_names: list[str] = model_meta["label_names"]
    model_info = model_meta["selected_model"] if model_choice == "selected" else model_meta["baseline_model"]
    model_path = (
        output_paths.selected_model_path if model_choice == "selected" else output_paths.baseline_model_path
    )
    pipeline = joblib.load(model_path)

    pred_ids, scores, score_type = predict_with_scores(pipeline, texts, label_names)
    results: list[dict[str, Any]] = []
    for i, text_val in enumerate(texts):
        pid = int(pred_ids[i])
        row_scores = scores[i]
        sorted_scores = sorted((float(v) for v in row_scores), reverse=True)
        margin_gap = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        results.append(
            {
                "text": text_val,
                "label_id": pid,
                "label": label_names[pid],
                "model": model_info["experiment_id"],
                "score_type": score_type,
                "score_meaning": model_info["score_description"],
                "margin_gap": round(float(margin_gap), 6),
                "scores": {label_names[k]: round(float(row_scores[k]), 6) for k in range(len(label_names))},
            }
        )
    return results, model_info


def run_predict(
    output_paths: OutputPaths,
    input_path: str | Path,
    output_file: str | Path,
    model_choice: str = "selected",
) -> list[dict[str, Any]]:
    """Load JSONL input, validate each line, run saved model, and write predictions JSONL."""
    in_p = Path(input_path)
    if not in_p.is_absolute():
        in_p = PROJECT_ROOT / in_p
    out_p = Path(output_file)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)

    records = validate_and_parse_jsonl(in_p)
    texts = [r["text"] for r in records]
    predictions, _ = predict_texts(texts, output_paths=output_paths, model_choice=model_choice)

    merged_outputs: list[dict[str, Any]] = []
    for rec, pred in zip(records, predictions):
        out_rec: dict[str, Any] = {}
        if "id" in rec:
            out_rec["id"] = rec["id"]
        out_rec.update(pred)
        merged_outputs.append(out_rec)

    with out_p.open("w", encoding="utf-8") as f:
        for item in merged_outputs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return merged_outputs
