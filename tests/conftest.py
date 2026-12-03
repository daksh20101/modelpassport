"""Fixtures that build tiny, realistic model folders on disk (no downloads needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

BASE = "Qwen/Qwen2.5-0.5B"

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
datasets:
  - PolyAI/banking77
pipeline_tag: text-classification
language: [en]
---
# banking77 intent classifier

LoRA adapter that classifies banking support messages into 77 intents.
"""

MANIFEST = {
    "schema": "modelpassport/training-manifest@0.1",
    "model_name": "banking77-qwen2.5-0.5b-lora",
    "version": "0.1.0",
    "license": "apache-2.0",
    "method": "lora",
    "base_model": {"id": BASE, "revision": "abc123", "license": "apache-2.0"},
    "teacher_model": None,
    "datasets": [{"id": "PolyAI/banking77", "license": "cc-by-4.0", "split": "train", "rows": 9002}],
    "hyperparameters": {"r": 16, "lora_alpha": 32, "learning_rate": 0.0002, "epochs": 3},
    "evaluation": {"dataset": "PolyAI/banking77", "split": "test", "metrics": {"accuracy": 0.912, "macro_f1": 0.905}},
    "created_at": "2026-12-03T10:00:00Z",
    "created_by": "tests",
}


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture
def adapter_dir(tmp_path: Path) -> Path:
    """A well-formed LoRA adapter folder that should pass the default policy."""
    folder = tmp_path / "banking77-adapter"
    folder.mkdir()
    tensors = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros((16, 896), dtype=np.float32),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": np.zeros((896, 16), dtype=np.float32),
        "base_model.model.score.weight": np.zeros((77, 896), dtype=np.float16),
    }
    save_file(tensors, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    _write_json(
        folder / "adapter_config.json",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": BASE,
            "task_type": "SEQ_CLS",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    (folder / "README.md").write_text(CARD, encoding="utf-8")
    _write_json(folder / "tokenizer_config.json", {"model_max_length": 64})
    _write_json(folder / "training_manifest.json", MANIFEST)
    return folder


@pytest.fixture
def expected_params() -> int:
    return 16 * 896 + 896 * 16 + 77 * 896
