import types

import pytest

pytest.importorskip("transformers")  # CI doesn't install transformers, so this file is skipped there

from modelpassport.integrations.hf import PassportCallback  # noqa: E402
from modelpassport.manifest import load_manifest  # noqa: E402


def test_callback_records_a_training_run(tmp_path):
    passport = PassportCallback(
        "banking77-test", license="apache-2.0", method="lora",
        base_model={"id": "Qwen/Qwen2.5-0.5B", "revision": "abc123", "license": "apache-2.0"},
        datasets=[{"id": "PolyAI/banking77", "license": "cc-by-4.0"}],
    )
    passport.add_hyperparameters(r=16, lora_alpha=32)
    args = types.SimpleNamespace(learning_rate=2e-4, num_train_epochs=3, per_device_train_batch_size=32, seed=42)

    passport.on_train_begin(args, None, None)
    passport.on_evaluate(args, None, None, metrics={"eval_accuracy": 0.88, "eval_loss": 0.4, "epoch": 1.0})
    passport.on_train_end(args, None, None)
    passport.on_evaluate(args, None, None, metrics={"test_accuracy": 0.91, "test_runtime": 2.0})

    m = load_manifest(passport.write(tmp_path, evaluation_dataset="PolyAI/banking77"))
    assert m.problems == []
    assert m.hyperparameters["learning_rate"] == 2e-4
    assert m.hyperparameters["r"] == 16
    assert m.metrics == {"accuracy": 0.91}
    assert m.evaluation["split"] == "test"
    assert "train_minutes" in m.environment
    assert "transformers" in m.environment