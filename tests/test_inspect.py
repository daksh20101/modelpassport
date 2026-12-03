import struct
from pathlib import Path

import pytest

from modelpassport.inspect import inspect_folder, read_safetensors_header


def test_reads_weights_without_loading(adapter_dir: Path, expected_params: int):
    m = inspect_folder(adapter_dir)
    assert m.weights.tensor_count == 3
    assert m.weights.parameter_count == expected_params
    assert m.weights.parameters_by_dtype == {"F32": 2 * 16 * 896, "F16": 77 * 896}
    assert m.weights.metadata == {"format": "pt"}


def test_detects_adapter_card_and_manifest(adapter_dir: Path):
    m = inspect_folder(adapter_dir)
    assert m.name == "banking77-qwen2.5-0.5b-lora"  # manifest name wins over folder name
    assert m.adapter.peft_type == "LORA"
    assert m.adapter.base_model == "Qwen/Qwen2.5-0.5B"
    assert m.card.license == "apache-2.0"
    assert m.card.datasets == ["PolyAI/banking77"]
    assert m.manifest.metrics["accuracy"] == pytest.approx(0.912)
    assert m.manifest.problems == []
    assert m.is_derivative
    assert set(m.base_model_ids) == {"adapter_config.json", "training_manifest.json", "README.md"}


def test_every_file_is_hashed_and_classified(adapter_dir: Path):
    m = inspect_folder(adapter_dir)
    kinds = {f.path: f.kind for f in m.files}
    assert kinds["adapter_model.safetensors"] == "weights"
    assert kinds["adapter_config.json"] == "config"
    assert kinds["tokenizer_config.json"] == "tokenizer"
    assert kinds["training_manifest.json"] == "manifest"
    assert all(len(f.sha256) == 64 for f in m.files)


def test_flags_pickle_files(adapter_dir: Path):
    (adapter_dir / "training_args.bin").write_bytes(b"\x80\x04fake pickle")
    m = inspect_folder(adapter_dir)
    assert [f.path for f in m.unsafe_files] == ["training_args.bin"]


def test_corrupt_safetensors_is_reported_not_fatal(adapter_dir: Path):
    (adapter_dir / "broken.safetensors").write_bytes(struct.pack("<Q", 10**12))
    m = inspect_folder(adapter_dir)
    assert any("broken.safetensors" in e for e in m.weights.errors)


def test_header_reader_rejects_short_files(tmp_path: Path):
    bad = tmp_path / "x.safetensors"
    bad.write_bytes(b"123")
    with pytest.raises(ValueError):
        read_safetensors_header(bad)


def test_not_a_folder_raises(tmp_path: Path):
    with pytest.raises(NotADirectoryError):
        inspect_folder(tmp_path / "missing")

def test_chat_template_is_a_tokenizer_file(adapter_dir: Path):
    (adapter_dir / "chat_template.jinja").write_text("{{ messages }}")
    kinds = {f.path: f.kind for f in inspect_folder(adapter_dir).files}
    assert kinds["chat_template.jinja"] == "tokenizer"
