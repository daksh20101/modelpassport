"""Training manifest: the lineage record a training pipeline writes next to the model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_ID = "modelpassport/training-manifest@0.1"
MANIFEST_FILENAME = "training_manifest.json"

# Methods that mean "this model was derived from another model".
DERIVATIVE_METHODS = {"lora", "qlora", "full", "fine-tune", "finetune", "sft", "dpo", "distillation"}


@dataclass
class ModelRef:
    id: str
    revision: str | None = None
    license: str | None = None


@dataclass
class DatasetRef:
    id: str
    license: str | None = None
    split: str | None = None
    rows: int | None = None
    revision: str | None = None


@dataclass
class TrainingManifest:
    path: str | None = None
    schema: str | None = None
    model_name: str | None = None
    version: str | None = None
    license: str | None = None
    method: str | None = None
    base_model: ModelRef | None = None
    teacher_model: ModelRef | None = None
    datasets: list[DatasetRef] = field(default_factory=list)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    created_by: str | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def metrics(self) -> dict[str, Any]:
        metrics = self.evaluation.get("metrics") if isinstance(self.evaluation, dict) else None
        return metrics if isinstance(metrics, dict) else {}


def _lower(value: Any) -> str | None:
    return str(value).lower() if value else None


def _model_ref(raw: Any, field_name: str, problems: list[str]) -> ModelRef | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return ModelRef(id=raw)
    if isinstance(raw, dict) and raw.get("id"):
        return ModelRef(id=str(raw["id"]), revision=raw.get("revision"), license=_lower(raw.get("license")))
    problems.append(f"'{field_name}' must be a string or an object with an 'id'")
    return None


def load_manifest(path: Path) -> TrainingManifest:
    manifest = TrainingManifest(path=path.name)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        manifest.problems.append(f"could not read manifest: {exc}")
        return manifest
    if not isinstance(raw, dict):
        manifest.problems.append("manifest must be a JSON object")
        return manifest

    manifest.schema = raw.get("schema")
    if manifest.schema != SCHEMA_ID:
        manifest.problems.append(f"unexpected schema '{manifest.schema}', expected '{SCHEMA_ID}'")

    manifest.model_name = raw.get("model_name")
    manifest.version = raw.get("version")
    manifest.license = _lower(raw.get("license"))
    manifest.method = _lower(raw.get("method"))
    manifest.base_model = _model_ref(raw.get("base_model"), "base_model", manifest.problems)
    manifest.teacher_model = _model_ref(raw.get("teacher_model"), "teacher_model", manifest.problems)

    for item in raw.get("datasets") or []:
        if isinstance(item, str):
            manifest.datasets.append(DatasetRef(id=item))
        elif isinstance(item, dict) and item.get("id"):
            manifest.datasets.append(
                DatasetRef(
                    id=str(item["id"]),
                    license=_lower(item.get("license")),
                    split=item.get("split"),
                    rows=item.get("rows"),
                    revision=item.get("revision"),
                )
            )
        else:
            manifest.problems.append("each dataset must be a string or an object with an 'id'")

    hyper = raw.get("hyperparameters") or {}
    manifest.hyperparameters = hyper if isinstance(hyper, dict) else {}
    evaluation = raw.get("evaluation") or {}
    manifest.evaluation = evaluation if isinstance(evaluation, dict) else {}
    environment = raw.get("environment") or {}
    manifest.environment = environment if isinstance(environment, dict) else {}
    manifest.created_at = raw.get("created_at")
    manifest.created_by = raw.get("created_by")
    return manifest
