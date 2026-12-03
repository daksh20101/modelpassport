import json
from pathlib import Path

import pytest

from modelpassport.inspect import inspect_folder
from modelpassport.policy import evaluate, load_policy


def statuses(folder: Path, policy_path=None) -> dict[str, str]:
    result = evaluate(inspect_folder(folder), load_policy(policy_path))
    return {f.rule: f.status for f in result.findings}


def test_well_formed_adapter_passes(adapter_dir: Path):
    result = evaluate(inspect_folder(adapter_dir), load_policy())
    assert result.passed, [f for f in result.findings if f.status == "fail"]
    assert statuses(adapter_dir)["base_model_consistent"] == "pass"


def test_pickle_file_fails(adapter_dir: Path):
    (adapter_dir / "pytorch_model.bin").write_bytes(b"\x80\x04")
    result = evaluate(inspect_folder(adapter_dir), load_policy())
    assert not result.passed
    assert statuses(adapter_dir)["safe_serialization"] == "fail"


def test_non_commercial_dataset_fails(adapter_dir: Path):
    manifest_path = adapter_dir / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["datasets"][0]["license"] = "cc-by-nc-4.0"
    manifest_path.write_text(json.dumps(manifest))
    assert statuses(adapter_dir)["dataset_licenses_allowed"] == "fail"


def test_base_model_mismatch_fails(adapter_dir: Path):
    config_path = adapter_dir / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = "meta-llama/Llama-3.1-8B"
    config_path.write_text(json.dumps(config))
    assert statuses(adapter_dir)["base_model_consistent"] == "fail"


def test_missing_license_fails_and_skips_allowed_check(adapter_dir: Path):
    (adapter_dir / "README.md").write_text("# no front matter\n")
    manifest_path = adapter_dir / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("license")
    manifest_path.write_text(json.dumps(manifest))
    s = statuses(adapter_dir)
    assert s["license_declared"] == "fail"
    assert s["license_allowed"] == "skip"


def test_missing_eval_is_warning_not_blocking(adapter_dir: Path):
    manifest_path = adapter_dir / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["evaluation"] = {}
    manifest_path.write_text(json.dumps(manifest))
    result = evaluate(inspect_folder(adapter_dir), load_policy())
    finding = next(f for f in result.findings if f.rule == "evaluation_present")
    assert finding.status == "fail" and finding.severity == "warning"
    assert result.passed and result.has_warnings


def test_custom_policy_can_allow_more_licenses(adapter_dir: Path, tmp_path: Path):
    manifest_path = adapter_dir / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["base_model"]["license"] = "llama3.1"
    manifest_path.write_text(json.dumps(manifest))
    assert statuses(adapter_dir)["upstream_licenses_allowed"] == "fail"

    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\nallowed_licenses: [apache-2.0, cc-by-4.0, llama3.1]\nrules: {}\n")
    assert statuses(adapter_dir, policy)["upstream_licenses_allowed"] == "pass"


def test_policy_rejects_unknown_rules(tmp_path: Path):
    policy = tmp_path / "bad.yaml"
    policy.write_text("version: 1\nrules:\n  not_a_rule: error\n")
    with pytest.raises(ValueError, match="unknown rule"):
        load_policy(policy)
