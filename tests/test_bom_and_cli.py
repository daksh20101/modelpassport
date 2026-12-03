import json
from pathlib import Path

from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator

from modelpassport.bom import build_bom
from modelpassport.cli import main
from modelpassport.inspect import inspect_folder
from modelpassport.policy import evaluate, load_policy


def _bom(folder: Path) -> dict:
    m = inspect_folder(folder)
    return build_bom(m, evaluate(m, load_policy()))


def test_bom_is_valid_cyclonedx_1_6(adapter_dir: Path):
    bom = _bom(adapter_dir)
    errors = JsonStrictValidator(SchemaVersion.V1_6).validate_str(json.dumps(bom))
    assert errors is None, errors


def test_bom_records_lineage_data_and_metrics(adapter_dir: Path):
    bom = _bom(adapter_dir)
    model = bom["metadata"]["component"]
    assert model["type"] == "machine-learning-model"
    assert model["licenses"] == [{"license": {"id": "Apache-2.0"}}]
    assert model["pedigree"]["ancestors"][0]["name"] == "Qwen/Qwen2.5-0.5B"
    assert model["pedigree"]["ancestors"][0]["version"] == "abc123"
    metrics = {p["type"]: p["value"] for p in model["modelCard"]["quantitativeAnalysis"]["performanceMetrics"]}
    assert metrics["accuracy"] == "0.912"
    datasets = [c for c in bom["components"] if c["type"] == "data"]
    assert datasets[0]["name"] == "PolyAI/banking77"
    assert datasets[0]["licenses"] == [{"license": {"id": "CC-BY-4.0"}}]
    assert bom["dependencies"][0]["dependsOn"] == ["data:PolyAI/banking77"]
    props = {p["name"]: p["value"] for p in model["properties"]}
    assert props["modelpassport:policy:overall"] == "pass"


def test_non_spdx_license_becomes_a_name(adapter_dir: Path):
    manifest_path = adapter_dir / "training_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["base_model"]["license"] = "llama3.1"
    manifest_path.write_text(json.dumps(manifest))
    bom = _bom(adapter_dir)
    ancestor = bom["metadata"]["component"]["pedigree"]["ancestors"][0]
    assert ancestor["licenses"] == [{"license": {"name": "llama3.1"}}]
    assert JsonStrictValidator(SchemaVersion.V1_6).validate_str(json.dumps(bom)) is None


def test_cli_writes_outputs_and_exits_zero(adapter_dir: Path, tmp_path: Path, capsys):
    out = tmp_path / "out"
    code = main(["scan", str(adapter_dir), "--out-dir", str(out)])
    assert code == 0
    assert (out / "passport.cdx.json").is_file()
    report = (out / "passport.md").read_text()
    assert "Policy verdict: PASSED" in report
    assert "policy: PASSED" in capsys.readouterr().out


def test_cli_exits_one_on_policy_failure(adapter_dir: Path, tmp_path: Path):
    (adapter_dir / "model.pt").write_bytes(b"\x80\x04")
    assert main(["scan", str(adapter_dir), "--out-dir", str(tmp_path / "o")]) == 1
    assert main(["scan", str(adapter_dir), "--out-dir", str(tmp_path / "o"), "--fail-on", "never"]) == 0


def test_cli_warnings_can_block(adapter_dir: Path, tmp_path: Path):
    (adapter_dir / "README.md").unlink()  # model_card is a warning by default
    assert main(["scan", str(adapter_dir), "--out-dir", str(tmp_path / "o")]) == 0
    assert main(["scan", str(adapter_dir), "--out-dir", str(tmp_path / "o"), "--fail-on", "warning"]) == 1


def test_cli_exits_two_for_missing_folder(tmp_path: Path):
    assert main(["scan", str(tmp_path / "nope")]) == 2

def test_metrics_are_not_double_counted(adapter_dir: Path):
    readme = adapter_dir / "README.md"
    readme.write_text(readme.read_text().replace(
        "language: [en]\n",
        "language: [en]\n"
        "model-index:\n"
        "  - name: banking77\n"
        "    results:\n"
        "      - dataset: {name: PolyAI/banking77, split: test}\n"
        "        metrics:\n"
        "          - {type: accuracy, value: 0.912}\n"
        "          - {type: macro_f1, value: 0.905}\n"
        "          - {type: latency_ms, value: 12}\n",
    ))
    m = inspect_folder(adapter_dir)
    assert [x["type"] for x in m.metrics] == ["accuracy", "macro_f1", "latency_ms"]
    assert m.metrics[2]["source"] == "model card"
    metrics = _bom(adapter_dir)["metadata"]["component"]["modelCard"]["quantitativeAnalysis"]["performanceMetrics"]
    assert len(metrics) == 3

def test_training_environment_is_reported(adapter_dir: Path, tmp_path: Path):
    path = adapter_dir / "training_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["environment"] = {"gpu": "Tesla T4", "train_minutes": 3.9}
    path.write_text(json.dumps(manifest))
    out = tmp_path / "o"
    assert main(["scan", str(adapter_dir), "--out-dir", str(out)]) == 0
    assert "gpu=Tesla T4" in (out / "passport.md").read_text()
    bom_text = (out / "passport.cdx.json").read_text()
    assert JsonStrictValidator(SchemaVersion.V1_6).validate_str(bom_text) is None

def test_report_has_evaluation_table(adapter_dir: Path, tmp_path: Path):
    out = tmp_path / "o"
    assert main(["scan", str(adapter_dir), "--out-dir", str(out)]) == 0
    report = (out / "passport.md").read_text()
    assert "## Evaluation" in report
    assert "| accuracy | 0.912 |" in report    