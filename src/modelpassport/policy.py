"""Policy checks: turn an inspection into pass / fail findings."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Callable

import yaml

from .inspect import ModelInspection

SEVERITIES = {"error", "warning", "off"}
UNKNOWN_LICENSES = {"other", "unknown", "none", ""}


@dataclass
class Finding:
    rule: str
    status: str  # pass | fail | warn | skip
    severity: str  # error | warning
    message: str

    @property
    def blocking(self) -> bool:
        return self.status == "fail" and self.severity == "error"


@dataclass
class Policy:
    allowed_licenses: set[str]
    rules: dict[str, str]
    source: str = "default"


@dataclass
class PolicyResult:
    policy_source: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(f.blocking for f in self.findings)

    @property
    def has_warnings(self) -> bool:
        return any(f.status in {"fail", "warn"} and not f.blocking for f in self.findings)

    def count(self, status: str) -> int:
        return sum(1 for f in self.findings if f.status == status)


# ---------------------------------------------------------------- loading

def load_policy(path: str | Path | None = None) -> Policy:
    if path is None:
        text = resources.files("modelpassport").joinpath("default_policy.yaml").read_text(encoding="utf-8")
        source = "default"
    else:
        text = Path(path).read_text(encoding="utf-8")
        source = str(path)
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise ValueError("policy file must be a YAML mapping")

    rules = raw.get("rules") or {}
    if not isinstance(rules, dict):
        raise ValueError("'rules' must be a mapping of rule -> severity")
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unknown rule(s) in policy: {', '.join(sorted(unknown))}")
    for rule, severity in rules.items():
        if severity not in SEVERITIES:
            raise ValueError(f"rule '{rule}' has invalid severity '{severity}' (use error, warning or off)")

    allowed = {str(x).lower() for x in raw.get("allowed_licenses") or []}
    return Policy(allowed_licenses=allowed, rules=dict(rules), source=source)


# ---------------------------------------------------------------- rules
# Each rule returns (status, message). Status: pass | fail | warn | skip.

RuleFn = Callable[[ModelInspection, Policy], tuple[str, str]]


def _known(license_id: str | None) -> bool:
    return bool(license_id) and license_id.lower() not in UNKNOWN_LICENSES


def rule_safe_serialization(m: ModelInspection, p: Policy) -> tuple[str, str]:
    bad = m.unsafe_files
    if bad:
        names = ", ".join(f.path for f in bad)
        return "fail", f"pickle-based files can run code when loaded: {names}"
    if not m.weight_files:
        return "warn", "no weight files found"
    return "pass", "all weight files use non-executable formats"


def rule_model_card(m: ModelInspection, p: Policy) -> tuple[str, str]:
    if not m.card.present:
        return "fail", "no README.md model card"
    if m.card.parse_error:
        return "fail", f"model card is present but {m.card.parse_error}"
    return "pass", "model card found"


def rule_license_declared(m: ModelInspection, p: Policy) -> tuple[str, str]:
    if _known(m.license):
        return "pass", f"license declared: {m.license}"
    return "fail", "the model does not declare a license (model card or manifest)"


def rule_license_allowed(m: ModelInspection, p: Policy) -> tuple[str, str]:
    if not _known(m.license):
        return "skip", "no license declared"
    if m.license.lower() in p.allowed_licenses:
        return "pass", f"'{m.license}' is allowed"
    return "fail", f"'{m.license}' is not on the allowed list"


def rule_base_model_declared(m: ModelInspection, p: Policy) -> tuple[str, str]:
    if not m.is_derivative:
        return "skip", "no sign this model was derived from another model"
    sources = m.base_model_ids
    if sources:
        return "pass", f"base model declared: {next(iter(sources.values()))}"
    return "fail", "the model looks derived (adapter or training method) but no base model is declared"


def rule_base_model_consistent(m: ModelInspection, p: Policy) -> tuple[str, str]:
    sources = m.base_model_ids
    if len(sources) < 2:
        return "skip", "fewer than two sources declare a base model"
    distinct = {v.strip().lower() for v in sources.values()}
    if len(distinct) == 1:
        return "pass", f"{len(sources)} sources agree on the base model"
    details = "; ".join(f"{src} says {val}" for src, val in sources.items())
    return "fail", f"sources disagree on the base model: {details}"


def rule_upstream_licenses_allowed(m: ModelInspection, p: Policy) -> tuple[str, str]:
    upstream = []
    if m.manifest and m.manifest.base_model:
        upstream.append(("base model", m.manifest.base_model))
    if m.manifest and m.manifest.teacher_model:
        upstream.append(("teacher model", m.manifest.teacher_model))
    if not upstream:
        if m.is_derivative:
            return "warn", "upstream licenses unknown (add base_model.license to the training manifest)"
        return "skip", "no upstream models"
    problems = []
    for role, ref in upstream:
        if not _known(ref.license):
            problems.append(f"{role} {ref.id} has no declared license")
        elif ref.license not in p.allowed_licenses:
            problems.append(f"{role} {ref.id} uses '{ref.license}', which is not allowed")
    if problems:
        return "fail", "; ".join(problems)
    return "pass", "base/teacher model licenses are allowed"


def rule_dataset_licenses_allowed(m: ModelInspection, p: Policy) -> tuple[str, str]:
    datasets: dict[str, str | None] = {}
    if m.manifest:
        datasets.update({d.id: d.license for d in m.manifest.datasets})
    for ds in m.card.datasets:
        datasets.setdefault(ds, None)
    if not datasets:
        return "skip", "no training datasets declared"
    disallowed = [f"{k} ({v})" for k, v in datasets.items() if _known(v) and v not in p.allowed_licenses]
    unknown = [k for k, v in datasets.items() if not _known(v)]
    if disallowed:
        return "fail", "dataset licenses not allowed: " + ", ".join(disallowed)
    if unknown:
        return "warn", "dataset licenses unknown: " + ", ".join(unknown)
    return "pass", f"{len(datasets)} dataset license(s) allowed"


def rule_evaluation_present(m: ModelInspection, p: Policy) -> tuple[str, str]:
    count = len(m.manifest.metrics) if m.manifest else 0
    count += len(m.card.metrics)
    if count:
        return "pass", f"{count} evaluation metric(s) recorded"
    return "fail", "no evaluation metrics in the manifest or model card"


RULES: dict[str, RuleFn] = {
    "safe_serialization": rule_safe_serialization,
    "model_card": rule_model_card,
    "license_declared": rule_license_declared,
    "license_allowed": rule_license_allowed,
    "base_model_declared": rule_base_model_declared,
    "base_model_consistent": rule_base_model_consistent,
    "upstream_licenses_allowed": rule_upstream_licenses_allowed,
    "dataset_licenses_allowed": rule_dataset_licenses_allowed,
    "evaluation_present": rule_evaluation_present,
}


def evaluate(inspection: ModelInspection, policy: Policy) -> PolicyResult:
    result = PolicyResult(policy_source=policy.source)
    for rule_name, fn in RULES.items():
        severity = policy.rules.get(rule_name, "warning")
        if severity == "off":
            continue
        status, message = fn(inspection, policy)
        result.findings.append(Finding(rule=rule_name, status=status, severity=severity, message=message))
    return result


def summarize(result: PolicyResult) -> dict[str, Any]:
    return {
        "passed": result.passed,
        "pass": result.count("pass"),
        "fail": result.count("fail"),
        "warn": result.count("warn"),
        "skip": result.count("skip"),
    }
