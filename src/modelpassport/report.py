"""Render a human-readable Markdown passport (good for pull-request comments)."""

from __future__ import annotations

from .inspect import ModelInspection, human_bytes, human_count
from .policy import PolicyResult

STATUS_LABEL = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "skip": "SKIP"}


def _cell(value: object) -> str:
    text = "—" if value in (None, "", []) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(m: ModelInspection, result: PolicyResult) -> str:
    lines: list[str] = []
    verdict = "PASSED" if result.passed else "FAILED"
    lines.append(f"# Model passport: `{m.name}`")
    lines.append("")
    lines.append(f"**Policy verdict: {verdict}** (policy: `{result.policy_source}`)  ")
    lines.append(
        f"{result.count('pass')} passed · {result.count('fail')} failed · "
        f"{result.count('warn')} warnings · {result.count('skip')} skipped"
    )
    lines.append("")

    # ---- identity & lineage ----
    lines.append("## Identity and lineage")
    lines.append("")
    lines.append("| Field | Value | Source |")
    lines.append("|---|---|---|")
    lines.append(f"| Name | {_cell(m.name)} | {'manifest' if m.manifest and m.manifest.model_name else 'folder name'} |")
    lines.append(f"| Version | {_cell(m.version)} | manifest |")
    license_source = "model card" if m.card.license else ("manifest" if m.manifest and m.manifest.license else "")
    lines.append(f"| License | {_cell(m.license)} | {_cell(license_source)} |")
    lines.append(f"| Architecture | {_cell(m.architecture)} | config.json |")
    lines.append(f"| Model type | {_cell(m.model_type)} | config.json |")
    if m.adapter:
        lines.append(
            f"| Adapter | {_cell(m.adapter.peft_type)} (r={_cell(m.adapter.r)}, alpha={_cell(m.adapter.lora_alpha)}) "
            f"| adapter_config.json |"
        )
    for source, base in m.base_model_ids.items():
        lines.append(f"| Base model | {_cell(base)} | {source} |")
    if m.manifest:
        lines.append(f"| Training method | {_cell(m.manifest.method)} | manifest |")
        if m.manifest.base_model:
            lines.append(f"| Base model license | {_cell(m.manifest.base_model.license)} | manifest |")
            lines.append(f"| Base model revision | {_cell(m.manifest.base_model.revision)} | manifest |")
        if m.manifest.teacher_model:
            t = m.manifest.teacher_model
            lines.append(f"| Teacher model | {_cell(t.id)} ({_cell(t.license)}) | manifest |")
        lines.append(f"| Created by | {_cell(m.manifest.created_by)} | manifest |")
        lines.append(f"| Created at | {_cell(m.manifest.created_at)} | manifest |")
    lines.append("")

    # ---- datasets ----
    datasets = {d.id: d for d in m.manifest.datasets} if m.manifest else {}
    card_only = [d for d in m.card.datasets if d not in datasets]
    if datasets or card_only:
        lines.append("## Training data")
        lines.append("")
        lines.append("| Dataset | License | Split | Rows | Source |")
        lines.append("|---|---|---|---|---|")
        for d in datasets.values():
            lines.append(f"| {_cell(d.id)} | {_cell(d.license)} | {_cell(d.split)} | {_cell(d.rows)} | manifest |")
        for d in card_only:
            lines.append(f"| {_cell(d)} | — | — | — | model card |")
        lines.append("")

    # ---- weights ----
    w = m.weights
    lines.append("## Weights (measured from files)")
    lines.append("")
    lines.append(f"- Parameters: **{human_count(w.parameter_count)}** ({w.parameter_count:,}) in {w.tensor_count} tensors")
    if w.parameters_by_dtype:
        dtypes = ", ".join(f"{k}: {human_count(v)}" for k, v in sorted(w.parameters_by_dtype.items()))
        lines.append(f"- Parameters by dtype: {dtypes}")
    for err in w.errors:
        lines.append(f"- Could not read: {err}")
    lines.append("")

    # ---- evaluation ----
    metric_rows = []
    if m.manifest:
        split = m.manifest.evaluation.get("split")
        dataset = m.manifest.evaluation.get("dataset")
        for k, v in m.manifest.metrics.items():
            metric_rows.append((k, v, dataset, split, "manifest"))
    for metric in m.card.metrics:
        metric_rows.append((metric["type"], metric["value"], metric.get("dataset"), metric.get("split"), "model card"))
    lines.append("## Evaluation")
    lines.append("")
    if metric_rows:
        lines.append("| Metric | Value | Dataset | Split | Source |")
        lines.append("|---|---|---|---|---|")
        for row in metric_rows:
            lines.append("| " + " | ".join(_cell(x) for x in row) + " |")
    else:
        lines.append("No evaluation metrics recorded.")
    lines.append("")

    # ---- policy ----
    lines.append("## Policy checks")
    lines.append("")
    lines.append("| Result | Rule | Severity | Details |")
    lines.append("|---|---|---|---|")
    for f in result.findings:
        lines.append(f"| {STATUS_LABEL[f.status]} | `{f.rule}` | {f.severity} | {_cell(f.message)} |")
    lines.append("")

    # ---- files ----
    lines.append("## Files")
    lines.append("")
    lines.append("| File | Kind | Format | Size | SHA-256 |")
    lines.append("|---|---|---|---|---|")
    for f in m.files:
        fmt = f.serialization or "—"
        if f.unsafe:
            fmt += " (UNSAFE)"
        lines.append(f"| `{f.path}` | {f.kind} | {fmt} | {human_bytes(f.size_bytes)} | `{f.sha256[:16]}…` |")
    lines.append("")

    if m.manifest and m.manifest.problems:
        lines.append("## Manifest problems")
        lines.append("")
        for p in m.manifest.problems:
            lines.append(f"- {p}")
        lines.append("")

    lines.append("_Generated by modelpassport. Hashes, formats and parameter counts are measured; "
                 "licenses and lineage are declared by the sources shown._")
    return "\n".join(lines) + "\n"
