from modelpassport.manifest import load_manifest
from modelpassport.recorder import ManifestRecorder
from modelpassport.cli import main


def test_recorder_writes_a_valid_manifest(tmp_path):
    rec = ManifestRecorder(
        "banking77-test", version="0.1.0", license="apache-2.0", method="lora",
        base_model={"id": "Qwen/Qwen2.5-0.5B", "revision": "abc123", "license": "apache-2.0"},
        datasets=[{"id": "PolyAI/banking77", "license": "cc-by-4.0", "split": "train", "rows": 9002}],
        created_by="tests",
    )
    rec.add_hyperparameters(r=16, learning_rate=2e-4)
    rec.record_metrics({"test_accuracy": 0.91, "test_loss": 0.31, "test_runtime": 2.4, "epoch": 3.0})
    path = rec.write(tmp_path, evaluation_dataset="PolyAI/banking77")
    m = load_manifest(path)
    assert m.problems == []
    assert m.metrics == {"accuracy": 0.91}
    assert m.evaluation["split"] == "test"
    assert m.hyperparameters["r"] == 16

def test_test_split_wins_and_eval_is_the_fallback():
    rec = ManifestRecorder("m", base_model={"id": "Qwen/Qwen2.5-0.5B"}, method="lora")
    rec.record_metrics({"eval_accuracy": 0.88, "epoch": 1.0})
    assert rec.to_dict()["evaluation"]["split"] == "eval"
    rec.record_metrics({"test_accuracy": 0.91})
    rec.record_metrics({"eval_accuracy": 0.90, "epoch": 2.0})
    evaluation = rec.to_dict()["evaluation"]
    assert evaluation["split"] == "test" and evaluation["metrics"] == {"accuracy": 0.91}


def test_recorded_manifest_passes_a_scan(adapter_dir, tmp_path):
    rec = ManifestRecorder(
        "banking77-test", license="apache-2.0", method="lora",
        base_model={"id": "Qwen/Qwen2.5-0.5B", "revision": "abc123", "license": "apache-2.0"},
        datasets=[{"id": "PolyAI/banking77", "license": "cc-by-4.0"}],
    )
    path = rec.write(adapter_dir)
    rec.record_metrics({"test_accuracy": 0.91})
    assert path == adapter_dir / "training_manifest.json"
    assert load_manifest(path).model_name == "banking77-test"
    assert main(["scan", str(adapter_dir), "--out-dir", str(tmp_path / "o")]) == 0
   