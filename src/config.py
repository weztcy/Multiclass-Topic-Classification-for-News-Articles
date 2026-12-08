"""Project configuration and path resolution utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SEED = 42
TOPIC_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


@dataclass(frozen=True)
class OutputPaths:
    """Resolved output directory paths for a run."""

    root: Path
    splits_dir: Path
    assignments_path: Path
    split_meta_path: Path
    data_audit_path: Path
    training_dir: Path
    experiments_csv: Path
    selection_json: Path
    models_dir: Path
    baseline_model_path: Path
    selected_model_path: Path
    model_meta_path: Path
    effective_config_path: Path
    metrics_dir: Path
    final_metrics_path: Path
    predictions_dir: Path
    eval_predictions_path: Path

    @classmethod
    def from_root(cls, output_dir: str | Path) -> "OutputPaths":
        out = Path(output_dir)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out = out.resolve()
        return cls(
            root=out,
            splits_dir=out / "splits",
            assignments_path=out / "splits" / "assignments.jsonl",
            split_meta_path=out / "splits" / "split_metadata.json",
            data_audit_path=out / "data_audit.json",
            training_dir=out / "training",
            experiments_csv=out / "training" / "experiments.csv",
            selection_json=out / "training" / "selection.json",
            models_dir=out / "models",
            baseline_model_path=out / "models" / "baseline.joblib",
            selected_model_path=out / "models" / "selected_model.joblib",
            model_meta_path=out / "models" / "metadata.json",
            effective_config_path=out / "effective_config.json",
            metrics_dir=out / "metrics",
            final_metrics_path=out / "metrics" / "final.json",
            predictions_dir=out / "predictions",
            eval_predictions_path=out / "predictions" / "evaluation.jsonl",
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.root,
            self.splits_dir,
            self.training_dir,
            self.models_dir,
            self.metrics_dir,
            self.predictions_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
