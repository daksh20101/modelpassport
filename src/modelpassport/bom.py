"""Build a CycloneDX 1.6 ML-BOM ("the passport") from an inspection and policy result."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .inspect import ModelInspection
from .manifest import DERIVATIVE_METHODS, ModelRef
from .policy import PolicyResult

SPEC_VERSION = "1.6"

# Hugging Face license strings -> SPDX ids. Anything not listed is emitted as a free-text name,
# because CycloneDX only accepts official SPDX ids in the `id` field.
SPDX_IDS = {
    "apache-2.0": "Apache-2.0",
    "mit": "MIT",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "cc-by-nc-sa-4.0": "CC-BY-NC-SA-4.0",
    "cc0-1.0": "CC0-1.0",
    "gpl-3.0": "GPL-3.0-only",
    "lgpl-3.0": "LGPL-3.0-only",
    "agpl-3.0": "AGPL-3.0-only",
    "mpl-2.0": "MPL-2.0",
}


def license_entry(license_id: str | None) -> list[dict[str, Any]]:
    if not license_id or license_id.lower() in {"other", "unknown", "none"}:
        return []
    spdx = SPDX_IDS.get(license_id.lower())
    if spdx:
        return [{"license": {"id": spdx}}]
    return [{"license": {"name": license_id}}]  # e.g. "llama3.1", "gemma", "openrail"


def _hf_url(model_or_dataset_id: str, dataset: bool = False) -> str | None:
    if "/" not in model_or_dataset_id or model_or_dataset_id.startswith(("/", ".")):
        return None  # looks like a local path, not a Hub id
    prefix = "https://huggingface.co/datasets/" if dataset else "https://huggingface.co/"
    return prefix + model_or_dataset_id


def _prop(name: str, value: Any) -> dict[str, str]:
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True)
    return {"name": f"modelpassport:{name}", "value": value}


def _aggregate_digest(inspection: ModelInspection) -> str | None:
    weights = sorted(inspection.weight_files, key=lambda f: f.path)
    if not weights:
        return None
    joined = "\n".join(f"{f.sha256}  {f.path}" for f in weights).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def _model_ref_component(ref: ModelRef, bom_ref: str | None = None) -> dict[str, Any]:
    comp: dict[str, Any] = {"type": "machine-learning-model", "name": ref.id}
    if bom_ref:
        comp["bom-ref"] = bom_ref
    if ref.revision:
        comp["version"] = ref.revision
    licenses = license_entry(ref.license)
    if licenses:
        comp["licenses"] = licenses
    url = _hf_url(ref.id)
    if url:
        comp["externalReferences"] = [{"type": "distribution", "url": url}]
    return comp


def build_bom(inspection: ModelInspection, policy_result: PolicyResult) -> dict[str, Any]:
    m = inspection
    model_ref = f"model:{m.name}"
    components: list[dict[str, Any]] = []
    depends_on: list[str] = []

    # ---- datasets (manifest is authoritative; the model card fills gaps) ----
    datasets: dict[str, dict[str, Any]] = {}
    if m.manifest:
        for d in m.manifest.datasets:
            datasets[d.id] = {"license": d.license, "split": d.split, "rows": d.rows, "revision": d.revision}
    for ds in m.card.datasets:
        datasets.setdefault(ds, {})
    dataset_refs = []
    for ds_id, info in datasets.items():
        ref = f"data:{ds_id}"
        dataset_refs.append({"ref": ref})
        depends_on.append(ref)
        comp: dict[str, Any] = {
            "type": "data",
            "bom-ref": ref,
            "name": ds_id,
            "data": [{"type": "dataset", "name": ds_id}],
        }
        if info.get("revision"):
            comp["version"] = str(info["revision"])
        licenses = license_entry(info.get("license"))
        if licenses:
            comp["licenses"] = licenses
        props = [_prop(f"dataset:{k}", str(v)) for k, v in info.items() if k in {"split", "rows"} and v is not None]
        if props:
            comp["properties"] = props
        url = _hf_url(ds_id, dataset=True)
        if url:
            comp["externalReferences"] = [{"type": "distribution", "url": url}]
        components.append(comp)

    # ---- teacher model (distillation) ----
    if m.manifest and m.manifest.teacher_model:
        teacher_ref = f"model:teacher:{m.manifest.teacher_model.id}"
        components.append(_model_ref_component(m.manifest.teacher_model, bom_ref=teacher_ref))
        depends_on.append(teacher_ref)

    # ---- model card section ----
    model_parameters: dict[str, Any] = {}
    method = m.manifest.method if m.manifest else None
    if method in DERIVATIVE_METHODS:
        model_parameters["approach"] = {"type": "supervised"}
    task = m.card.pipeline_tag or (m.adapter.task_type if m.adapter else None)
    if task:
        model_parameters["task"] = str(task)
    if m.model_type:
        model_parameters["architectureFamily"] = str(m.model_type)
    if m.architecture:
        model_parameters["modelArchitecture"] = str(m.architecture)
    if dataset_refs:
        model_parameters["datasets"] = dataset_refs

    metrics = []
    if m.manifest:
        split = m.manifest.evaluation.get("split")
        for name, value in m.manifest.metrics.items():
            entry = {"type": str(name), "value": str(value)}
            if split:
                entry["slice"] = str(split)
            metrics.append(entry)
    for metric in m.card.metrics:
        entry = {"type": str(metric["type"]), "value": str(metric["value"])}
        slice_ = metric.get("split") or metric.get("dataset")
        if slice_:
            entry["slice"] = str(slice_)
        metrics.append(entry)

    model_card: dict[str, Any] = {}
    if model_parameters:
        model_card["modelParameters"] = model_parameters
    if metrics:
        model_card["quantitativeAnalysis"] = {"performanceMetrics": metrics}

    # ---- properties: measured facts + policy evidence ----
    w = m.weights
    props = [
        _prop("weights:parameter_count", str(w.parameter_count)),
        _prop("weights:tensor_count", str(w.tensor_count)),
        _prop("weights:parameters_by_dtype", w.parameters_by_dtype),
        _prop("files:count", str(len(m.files))),
        _prop("files:unsafe", [f.path for f in m.unsafe_files]),
        _prop("serialization:safe", "true" if not m.unsafe_files else "false"),
    ]
    if m.adapter:
        props.append(_prop("adapter:peft_type", str(m.adapter.peft_type)))
        props.append(_prop("adapter:r", str(m.adapter.r)))
        props.append(_prop("adapter:lora_alpha", str(m.adapter.lora_alpha)))
        props.append(_prop("adapter:target_modules", m.adapter.target_modules))
    if m.manifest:
        if m.manifest.method:
            props.append(_prop("training:method", m.manifest.method))
        if m.manifest.hyperparameters:
            props.append(_prop("training:hyperparameters", m.manifest.hyperparameters))
        if m.manifest.created_by:
            props.append(_prop("training:created_by", str(m.manifest.created_by)))
        if m.manifest.created_at:
            props.append(_prop("training:created_at", str(m.manifest.created_at)))
    props.append(_prop("policy:source", policy_result.policy_source))
    props.append(_prop("policy:overall", "pass" if policy_result.passed else "fail"))
    for f in policy_result.findings:
        props.append(_prop(f"policy:{f.rule}", f"{f.status} ({f.severity}): {f.message}"))

    # ---- the model itself ----
    model: dict[str, Any] = {"type": "machine-learning-model", "bom-ref": model_ref, "name": m.name}
    if m.version:
        model["version"] = str(m.version)
    licenses = license_entry(m.license)
    if licenses:
        model["licenses"] = licenses
    digest = _aggregate_digest(m)
    if digest:
        model["hashes"] = [{"alg": "SHA-256", "content": digest}]

    base_id = next(iter(m.base_model_ids.values()), None)
    if base_id:
        base = m.manifest.base_model if (m.manifest and m.manifest.base_model) else ModelRef(id=base_id)
        if m.adapter and m.adapter.base_model_revision and not base.revision:
            base = ModelRef(id=base.id, revision=m.adapter.base_model_revision, license=base.license)
        model["pedigree"] = {"ancestors": [_model_ref_component(base)]}
    if model_card:
        model["modelCard"] = model_card
    model["properties"] = props

    bom: dict[str, Any] = {
        "bomFormat": "CycloneDX",
        "specVersion": SPEC_VERSION,
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tools": {
                "components": [
                    {"type": "application", "name": "modelpassport", "version": __version__}
                ]
            },
            "component": model,
        },
        "components": components,
        "dependencies": [{"ref": model_ref, "dependsOn": depends_on}],
    }
    return bom
