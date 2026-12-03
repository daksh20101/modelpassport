"""Parse a Hugging Face style model card (README.md with YAML front matter)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelCard:
    present: bool = False
    path: str | None = None
    license: str | None = None
    license_name: str | None = None
    base_models: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    pipeline_tag: str | None = None
    language: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    body_chars: int = 0
    parse_error: str | None = None


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def split_front_matter(text: str) -> tuple[str | None, str]:
    """Return (yaml_text, body). yaml_text is None when there is no front matter."""
    if not text.startswith("---"):
        return None, text
    lines = text.splitlines()
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "\n".join(lines[1:i]), "\n".join(lines[i + 1 :])
    return None, text


def _metrics_from_model_index(model_index: Any) -> list[dict[str, Any]]:
    """Flatten the `model-index` block into simple metric records."""
    metrics: list[dict[str, Any]] = []
    if not isinstance(model_index, list):
        return metrics
    for entry in model_index:
        for result in (entry or {}).get("results", []) or []:
            dataset = (result or {}).get("dataset", {}) or {}
            for metric in (result or {}).get("metrics", []) or []:
                if not isinstance(metric, dict) or "value" not in metric:
                    continue
                metrics.append(
                    {
                        "type": str(metric.get("type") or metric.get("name") or "metric"),
                        "value": metric.get("value"),
                        "dataset": dataset.get("name") or dataset.get("type"),
                        "split": dataset.get("split"),
                    }
                )
    return metrics


def read_model_card(folder: Path) -> ModelCard:
    path = folder / "README.md"
    if not path.is_file():
        return ModelCard()

    text = path.read_text(encoding="utf-8", errors="replace")
    card = ModelCard(present=True, path="README.md")
    yaml_text, body = split_front_matter(text)
    card.body_chars = len(body.strip())
    if yaml_text is None:
        return card

    try:
        meta = yaml.safe_load(yaml_text) or {}
    except yaml.YAMLError as exc:  # keep going; report the problem instead of crashing
        card.parse_error = f"invalid YAML front matter: {exc}"
        return card
    if not isinstance(meta, dict):
        card.parse_error = "front matter is not a mapping"
        return card

    license_value = meta.get("license")
    card.license = str(license_value).lower() if license_value else None
    card.license_name = meta.get("license_name")
    card.base_models = _as_list(meta.get("base_model"))
    card.datasets = _as_list(meta.get("datasets"))
    card.pipeline_tag = meta.get("pipeline_tag")
    card.language = _as_list(meta.get("language"))
    card.tags = _as_list(meta.get("tags"))
    card.metrics = _metrics_from_model_index(meta.get("model-index"))
    return card
