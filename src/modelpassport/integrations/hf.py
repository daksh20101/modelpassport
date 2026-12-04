"""Hugging Face Trainer integration: record a training manifest while you train.

Usage:
    passport = PassportCallback("my-model", license="apache-2.0", method="lora", base_model={...}, datasets=[...])
    trainer = Trainer(..., callbacks=[passport])
    trainer.train()
    trainer.evaluate(test_set, metric_key_prefix="test")
    passport.write(output_dir, evaluation_dataset="org/dataset")
"""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from ..recorder import ManifestRecorder

# TrainingArguments fields worth keeping as evidence.
TRAINING_ARG_FIELDS = (
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "weight_decay",
    "seed",
    "fp16",
    "bf16",
)


class PassportCallback(TrainerCallback):
    """Pass to Trainer(callbacks=[...]), then call .write(folder) after saving the model."""

    def __init__(self, model_name: str, **recorder_kwargs: Any) -> None:
        self.recorder = ManifestRecorder(model_name, **recorder_kwargs)
        self._started_at: float | None = None

    # ---- Trainer events ----

    def on_train_begin(self, args, state, control, **kwargs):
        settings = {name: getattr(args, name) for name in TRAINING_ARG_FIELDS if hasattr(args, name)}
        self.recorder.add_hyperparameters(**settings)
        self.recorder.set_environment(python=platform.python_version(), **_library_versions())
        self._started_at = time.time()

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            self.recorder.record_metrics(metrics)

    def on_train_end(self, args, state, control, **kwargs):
        if self._started_at is not None:
            self.recorder.set_environment(train_minutes=round((time.time() - self._started_at) / 60, 1))

    # ---- convenience ----

    def add_hyperparameters(self, **values: Any) -> None:
        """Record settings Trainer doesn't know about (e.g. LoRA rank, max_length)."""
        self.recorder.add_hyperparameters(**values)

    def write(self, folder: str | Path, evaluation_dataset: str | None = None) -> Path:
        return self.recorder.write(folder, evaluation_dataset)


def _library_versions() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import peft

        info["peft"] = peft.__version__
    except ImportError:
        pass
    return info