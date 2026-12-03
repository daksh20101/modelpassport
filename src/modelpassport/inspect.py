"""Inspect a local model folder without ever loading the weights."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .manifest import DERIVATIVE_METHODS, MANIFEST_FILENAME, TrainingManifest, load_manifest
from .modelcard import ModelCard, read_model_card

# Formats built on Python pickle can execute arbitrary code when loaded.
# Note: Hugging Face Trainer also writes `training_args.bin`, which is a pickle.
PICKLE_EXTENSIONS = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib"}
SERIALIZATION_BY_EXTENSION = {
    ".safetensors": "safetensors",
    ".gguf": "gguf",
    ".onnx": "onnx",
    ".h5": "hdf5",
    ".keras": "keras",
    ".msgpack": "msgpack",
    **{ext: "pickle" for ext in PICKLE_EXTENSIONS},
}
CONFIG_FILES = {"config.json", "adapter_config.json", "generation_config.json"}
TOKENIZER_HINTS = ("tokenizer", "vocab", "merges", "special_tokens_map", "spiece", "chat_template", "added_tokens")
SKIP_DIRS = {".git", "__pycache__", ".cache", ".ipynb_checkpoints"}
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MB; real headers are far smaller


@dataclass
class FileInfo:
    path: str
    size_bytes: int
    sha256: str
    kind: str  # weights | config | tokenizer | docs | manifest | other
    serialization: str | None = None
    unsafe: bool = False


@dataclass
class WeightsSummary:
    files: list[str] = field(default_factory=list)
    tensor_count: int = 0
    parameter_count: int = 0
    parameters_by_dtype: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class AdapterInfo:
    peft_type: str | None = None
    base_model: str | None = None
    base_model_revision: str | None = None
    task_type: str | None = None
    r: int | None = None
    lora_alpha: float | None = None
    target_modules: list[str] = field(default_factory=list)


@dataclass
class ModelInspection:
    root: str
    name: str
    files: list[FileInfo] = field(default_factory=list)
    weights: WeightsSummary = field(default_factory=WeightsSummary)
    architecture: str | None = None
    model_type: str | None = None
    config: dict[str, Any] | None = None
    adapter: AdapterInfo | None = None
    card: ModelCard = field(default_factory=ModelCard)
    manifest: TrainingManifest | None = None

    # ---- derived views used by policy, BOM and report ----

    @property
    def unsafe_files(self) -> list[FileInfo]:
        return [f for f in self.files if f.unsafe]

    @property
    def weight_files(self) -> list[FileInfo]:
        return [f for f in self.files if f.kind == "weights"]

    @property
    def license(self) -> str | None:
        """Declared license of this model: the model card wins, then the manifest."""
        return self.card.license or (self.manifest.license if self.manifest else None)

    @property
    def base_model_ids(self) -> dict[str, str]:
        """Base model as declared by each source: {source: model_id}."""
        sources: dict[str, str] = {}
        if self.adapter and self.adapter.base_model:
            sources["adapter_config.json"] = self.adapter.base_model
        if self.manifest and self.manifest.base_model:
            sources[MANIFEST_FILENAME] = self.manifest.base_model.id
        if self.card.base_models:
            sources["README.md"] = self.card.base_models[0]
        return sources

    @property
    def is_derivative(self) -> bool:
        if self.adapter is not None or self.card.base_models:
            return True
        return bool(self.manifest and self.manifest.method in DERIVATIVE_METHODS)

    @property
    def metrics(self) -> list[dict[str, Any]]:
        """Every evaluation metric once. The manifest wins; the model card only fills gaps."""
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        if self.manifest:
            evaluation = self.manifest.evaluation
            for name, value in self.manifest.metrics.items():
                rows.append({"type": str(name), "value": value, "dataset": evaluation.get("dataset"),
                             "split": evaluation.get("split"), "source": "manifest"})
                seen.add(str(name).lower())
        for metric in self.card.metrics:
            if metric["type"].lower() not in seen:
                rows.append({**metric, "source": "model card"})
                seen.add(metric["type"].lower())
        return rows
    
    @property
    def version(self) -> str | None:
        return self.manifest.version if self.manifest else None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a .safetensors file.

    Format: 8-byte little-endian unsigned length N, then N bytes of UTF-8 JSON,
    then the raw tensor bytes. We never touch the tensor bytes.
    """
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("file is shorter than 8 bytes")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER:
            raise ValueError(f"implausible header length {header_len}")
        raw = handle.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated header")
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header is not a JSON object")
    return header


def _classify(rel_path: str) -> tuple[str, str | None, bool]:
    name = rel_path.rsplit("/", 1)[-1].lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    serialization = SERIALIZATION_BY_EXTENSION.get(ext)
    if serialization:
        return "weights", serialization, serialization == "pickle"
    if name == MANIFEST_FILENAME:
        return "manifest", None, False
    if name in CONFIG_FILES:
        return "config", None, False
    if any(hint in name for hint in TOKENIZER_HINTS):
        return "tokenizer", None, False
    if name.endswith(".md"):
        return "docs", None, False
    return "other", None, False


def _summarize_safetensors(root: Path, files: list[FileInfo]) -> WeightsSummary:
    summary = WeightsSummary()
    for info in files:
        if info.serialization != "safetensors":
            continue
        summary.files.append(info.path)
        try:
            header = read_safetensors_header(root / info.path)
        except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            summary.errors.append(f"{info.path}: {exc}")
            continue
        for key, entry in header.items():
            if key == "__metadata__":
                if isinstance(entry, dict):
                    summary.metadata.update({str(k): str(v) for k, v in entry.items()})
                continue
            if not isinstance(entry, dict) or "shape" not in entry:
                summary.errors.append(f"{info.path}: tensor '{key}' has no shape")
                continue
            count = math.prod(int(d) for d in entry["shape"]) if entry["shape"] else 1
            dtype = str(entry.get("dtype", "UNKNOWN"))
            summary.tensor_count += 1
            summary.parameter_count += count
            summary.parameters_by_dtype[dtype] = summary.parameters_by_dtype.get(dtype, 0) + count
    return summary


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _adapter_info(raw: dict[str, Any]) -> AdapterInfo:
    targets = raw.get("target_modules") or []
    if isinstance(targets, str):
        targets = [targets]
    return AdapterInfo(
        peft_type=raw.get("peft_type"),
        base_model=raw.get("base_model_name_or_path"),
        base_model_revision=raw.get("revision"),
        task_type=raw.get("task_type"),
        r=raw.get("r"),
        lora_alpha=raw.get("lora_alpha"),
        target_modules=[str(t) for t in targets],
    )


def inspect_folder(folder: str | Path, manifest_path: str | Path | None = None) -> ModelInspection:
    root = Path(folder).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a folder: {root}")

    files: list[FileInfo] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        rel = path.relative_to(root).as_posix()
        kind, serialization, unsafe = _classify(rel)
        files.append(
            FileInfo(
                path=rel,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                kind=kind,
                serialization=serialization,
                unsafe=unsafe,
            )
        )

    inspection = ModelInspection(root=str(root), name=root.name, files=files)
    inspection.weights = _summarize_safetensors(root, files)

    config = _read_json(root / "config.json")
    if config:
        inspection.config = config
        archs = config.get("architectures") or []
        inspection.architecture = archs[0] if archs else None
        inspection.model_type = config.get("model_type")

    adapter_raw = _read_json(root / "adapter_config.json")
    if adapter_raw:
        inspection.adapter = _adapter_info(adapter_raw)

    inspection.card = read_model_card(root)

    manifest_file = Path(manifest_path) if manifest_path else root / MANIFEST_FILENAME
    if manifest_file.is_file():
        inspection.manifest = load_manifest(manifest_file)
        if inspection.manifest.model_name:
            inspection.name = inspection.manifest.model_name

    return inspection


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"


def human_count(n: int) -> str:
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= threshold:
            return f"{n / threshold:.2f}{suffix}"
    return str(n)
