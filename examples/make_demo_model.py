"""Create a tiny fake LoRA adapter folder so you can try modelpassport without a GPU.

Usage:
    pip install numpy safetensors
    python examples/make_demo_model.py demo-adapter            # clean model, should PASS
    python examples/make_demo_model.py demo-bad --problems     # adds problems, should FAIL
    modelpassport scan demo-adapter
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

BASE = "Qwen/Qwen2.5-0.5B"


def main(target: str, problems: bool) -> None:
    folder = Path(target)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros((16, 896), dtype=np.float32),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": np.zeros((896, 16), dtype=np.float32),
            "base_model.model.score.weight": np.zeros((77, 896), dtype=np.float32),
        },
        str(folder / "adapter_model.safetensors"),
    )
    adapter_base = "meta-llama/Llama-3.1-8B" if problems else BASE
    (folder / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "base_model_name_or_path": adapter_base, "task_type": "SEQ_CLS",
             "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
            indent=2,
        )
    )
    (folder / "README.md").write_text(
        "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen2.5-0.5B\ndatasets: [PolyAI/banking77]\n"
        "pipeline_tag: text-classification\n---\n# Demo banking77 adapter\n"
    )
    dataset_license = "cc-by-nc-4.0" if problems else "cc-by-4.0"
    manifest = {
        "schema": "modelpassport/training-manifest@0.1",
        "model_name": folder.name,
        "version": "0.1.0",
        "license": "apache-2.0",
        "method": "lora",
        "base_model": {"id": BASE, "revision": "demo-revision", "license": "apache-2.0"},
        "datasets": [{"id": "PolyAI/banking77", "license": dataset_license, "split": "train", "rows": 9002}],
        "hyperparameters": {"r": 16, "lora_alpha": 32, "learning_rate": 0.0002, "epochs": 3},
        "evaluation": {"dataset": "PolyAI/banking77", "split": "test", "metrics": {"accuracy": 0.91}},
        "created_by": "demo",
    }
    (folder / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
    if problems:
        (folder / "training_args.bin").write_bytes(b"\x80\x04 pretend this is a pickle")
    print(f"created {folder}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "demo-adapter", problems="--problems" in sys.argv)
