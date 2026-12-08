"""Main CLI entrypoint for AG News multiclass topic classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_SEED, OutputPaths
from src.evaluate import run_evaluate
from src.predict import InferenceValidationError, run_predict
from src.prepare import run_prepare
from src.train import run_train


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument(
        "--output-dir",
        default=None,
        help=f"Output artifact directory (default: {DEFAULT_OUTPUT_DIR.name})",
    )

    parser = argparse.ArgumentParser(
        description="Multiclass Topic Classification for News Articles (AG News)",
        parents=[common],
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prep = subparsers.add_parser("prepare", parents=[common], help="Audit dataset and build split artifacts")
    p_prep.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for splitting")
    p_prep.add_argument("--val-fraction", type=float, default=0.10, help="Validation fraction from clean train")
    p_prep.add_argument("--max-train-rows", type=int, default=None, help="Optional stratified cap on train rows (smoke run)")
    p_prep.add_argument("--max-val-rows", type=int, default=None, help="Optional stratified cap on validation rows (smoke run)")
    p_prep.add_argument("--max-test-rows", type=int, default=None, help="Optional stratified cap on test rows (smoke run)")

    p_train = subparsers.add_parser("train", parents=[common], help="Train baseline and SVM candidates on prepared splits")
    p_train.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for training")

    subparsers.add_parser("evaluate", parents=[common], help="Evaluate locked baseline and selected model on test split")

    p_pred = subparsers.add_parser("predict", parents=[common], help="Run inference on JSONL input using saved model")
    p_pred.add_argument("--input", required=True, help="Path to input JSONL file with 'text' field")
    p_pred.add_argument("--output", required=True, help="Path to output JSONL predictions file")
    p_pred.add_argument(
        "--model",
        choices=["selected", "baseline"],
        default="selected",
        help="Which saved model artifact to use",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    # Parse global --output-dir before and after subcommand cleanly (disable abbrev so --output != --output-dir)
    pre_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre_parser.add_argument("--output-dir", default=None)
    pre_ns, _ = pre_parser.parse_known_args(argv)

    args = parser.parse_args(argv)
    out_dir = args.output_dir or pre_ns.output_dir or str(DEFAULT_OUTPUT_DIR)
    output_paths = OutputPaths.from_root(out_dir)

    if args.command == "prepare":
        audit = run_prepare(
            output_paths=output_paths,
            seed=args.seed,
            dataset_dir=DEFAULT_DATASET_DIR,
            val_fraction=args.val_fraction,
            max_train_rows=args.max_train_rows,
            max_val_rows=args.max_val_rows,
            max_test_rows=args.max_test_rows,
        )
        summary = {
            "command": "prepare",
            "output_dir": str(output_paths.root),
            "split_id": audit["split_id"],
            "seed": audit["seed"],
            "is_subset": audit["is_subset"],
            "final_counts": {k: v["num_rows"] for k, v in audit["final_splits"].items()},
            "removed_counts": audit["leakage_and_duplicates"]["removed_counts"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "train":
        selection = run_train(
            output_paths=output_paths,
            seed=args.seed,
            dataset_dir=DEFAULT_DATASET_DIR,
        )
        print(
            json.dumps(
                {
                    "command": "train",
                    "output_dir": str(output_paths.root),
                    "baseline": selection["baseline"]["experiment_id"],
                    "baseline_val_macro_f1": selection["baseline"]["val_macro_f1"],
                    "selected": selection["selected"]["experiment_id"],
                    "selected_val_macro_f1": selection["selected"]["val_macro_f1"],
                    "val_macro_f1_delta": selection["val_macro_f1_delta_over_baseline"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        final_metrics = run_evaluate(
            output_paths=output_paths,
            dataset_dir=DEFAULT_DATASET_DIR,
        )
        print(
            json.dumps(
                {
                    "command": "evaluate",
                    "output_dir": str(output_paths.root),
                    "split": final_metrics["split"],
                    "test_size": final_metrics["test_size"],
                    "baseline_test_macro_f1": final_metrics["test_evaluation"]["baseline"]["overall"]["macro_f1"],
                    "selected_test_macro_f1": final_metrics["test_evaluation"]["selected"]["overall"]["macro_f1"],
                    "macro_f1_delta": final_metrics["test_evaluation"]["comparison"]["macro_f1_delta"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        try:
            outputs = run_predict(
                output_paths=output_paths,
                input_path=args.input,
                output_file=args.output,
                model_choice=args.model,
            )
        except InferenceValidationError as exc:
            print(f"Validation error: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "command": "predict",
                    "output_dir": str(output_paths.root),
                    "num_predictions": len(outputs),
                    "output_file": str(args.output),
                    "predictions_preview": [
                        {"label_id": o["label_id"], "label": o["label"], "margin_gap": o["margin_gap"]}
                        for o in outputs
                    ],
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
