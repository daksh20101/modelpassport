"""Record training evidence as it happens and write training_manifest.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .manifest import MANIFEST_FILENAME, SCHEMA_ID

# Keys Hugging Face adds to every evaluation that are not quality metrics.
IGNORED_METRIC_SUFFIXES = ("loss", "runtime", "samples_per_second", "steps_per_second")
SPLIT_PREFIXES = ("eval", "test")


class ManifestRecorder:
    def __init__(self, model_name, *, version="0.1.0", license=None, method=None,
                 base_model=None, teacher_model=None, datasets=None, created_by=None):
        self.model_name = model_name
        self.version = version
        self.license = license
        self.method = method
        self.base_model = base_model
        self.teacher_model = teacher_model
        self.datasets = list(datasets or [])
        self.created_by = created_by
        self.hyperparameters: dict[str, Any] = {}
        self.environment: dict[str, Any] = {}
        self.metrics_by_split: dict[str, dict[str, Any]] = {}

    def add_hyperparameters(self, **values: Any) -> None:
        self.hyperparameters.update(values)

    def set_environment(self, **values: Any) -> None:
        self.environment.update(values)

    def record_metrics(self, metrics: dict[str, Any]) -> None:
        """Accept a Hugging Face metrics dict, e.g. {"test_accuracy": 0.91, "test_loss": 0.3, "epoch": 3.0}."""
        for key, value in metrics.items():
            split, _, name = key.partition("_")  # "test_accuracy" -> "test", "accuracy"
            if split not in SPLIT_PREFIXES or not name:
                continue  # drops "epoch" and anything unexpected
            if name.endswith(IGNORED_METRIC_SUFFIXES):
                continue  # drops loss, runtime, speed
            self.metrics_by_split.setdefault(split, {})[name] = value  # later calls overwrite earlier ones

    def to_dict(self, evaluation_dataset: str | None = None) -> dict[str, Any]:
        split = None
        for candidate in ("test", "eval"):  # prefer test results; fall back to validation
            if self.metrics_by_split.get(candidate):
                split = candidate
                break
        evaluation = {}
        if split:
            evaluation = {"dataset": evaluation_dataset, "split": split,
                          "metrics": dict(self.metrics_by_split[split])}
        return {
            "schema": SCHEMA_ID,
            "model_name": self.model_name,
            "version": self.version,
            "license": self.license,
            "method": self.method,
            "base_model": self.base_model,
            "teacher_model": self.teacher_model,
            "datasets": self.datasets,
            "hyperparameters": self.hyperparameters,
            "evaluation": evaluation,
            "environment": self.environment,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "created_by": self.created_by,
        }

    def write(self, folder: str | Path, evaluation_dataset: str | None = None) -> Path:
        path = Path(folder) / MANIFEST_FILENAME
        path.write_text(json.dumps(self.to_dict(evaluation_dataset), indent=2) + "\n", encoding="utf-8")
        return path