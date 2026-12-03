# modelpassport: Design (v0.1)

## Problem
Companies are moving from renting frontier models through APIs to owning smaller fine-tuned or distilled open-weight models. Owning a model means owning the questions a vendor used to answer:

- Where did this model come from? Which base model, which adapter, which teacher?
- What data trained it, and are we allowed to use that data?
- Is the file safe to load? (Pickle-based weights can run arbitrary code when loaded.)
- How well does it perform, and how do we know?
- Can we prove all of this to an auditor, a customer or a regulator?

Today these answers live in people's heads, Slack threads and half-filled model cards. Model cards and software bills of materials rarely give **verifiable, machine-readable** evidence.

## Goal
One command that inspects a model and produces its **passport**:

1. A **CycloneDX 1.6 ML-BOM** (machine-readable, standard format other tools can consume)
2. A **Markdown report** a human can read in a pull request
3. A **policy verdict** (pass or fail) with a CI-friendly exit code

## v0.1 scope
**In scope**
- Scan a **local model folder** (full model or LoRA adapter)
- Inventory every file with SHA-256 hashes and its serialization format
- Flag unsafe (pickle-based) serialization
- Read safetensors headers to count parameters and dtypes **without loading weights**
- Parse `config.json`, `adapter_config.json` and the model card (`README.md` YAML front matter)
- Read an optional `training_manifest.json` (lineage: base model, teacher, datasets, hyperparameters, evaluation)
- Run a configurable YAML policy
- Emit CycloneDX JSON + Markdown, exit 0/1/2

**Out of scope for v0.1** (see ROADMAP.md)
- Scanning directly from the Hugging Face Hub
- Deep pickle opcode analysis
- Full license-compatibility reasoning (SPDX expressions, custom model licenses)
- Signing and verification
- Comparing two model versions (eval gate)
- Mapping to regulatory documentation (NIST AI RMF, EU AI Act)

## Architecture
```
            ┌───────────────┐
 folder ──▶ │  inspect.py   │──┐   files, hashes, formats, safetensors headers,
            └───────────────┘  │   config, adapter config
            ┌───────────────┐  │
 README ──▶ │ modelcard.py  │──┤   license, base_model, datasets, model-index metrics
            └───────────────┘  │
            ┌───────────────┐  ├──▶ ModelInspection ──▶ policy.py ──▶ PolicyResult
 manifest ▶ │ manifest.py   │──┘                              │
            └───────────────┘                                 ▼
                                               bom.py (CycloneDX)   report.py (Markdown)
                                                         │                 │
                                                         └──── cli.py ─────┘
                                                              exit code 0 / 1 / 2
```

Design choices:
- **Read, never load.** The scanner never imports torch or deserializes weights. Safetensors headers are parsed directly (8-byte length + JSON). That makes the tool fast, safe to run on untrusted models, and light to install (only PyYAML).
- **Evidence over claims.** Hashes, parameter counts and formats are measured from the files. Licenses and lineage are declared, and the report shows which source each value came from.
- **Policy as data.** Rules and severities live in YAML, so a company can tighten or relax them without code changes.

## Inputs
### Model folder
Any folder containing some of: `*.safetensors`, `*.bin`/`*.pt` (pickle), `config.json`, `adapter_config.json`, `README.md`, tokenizer files.

### Training manifest (`training_manifest.json`, optional)
Written by the training pipeline (see `examples/` and the week-1 notebook). Schema id: `modelpassport/training-manifest@0.1`.

```json
{
  "schema": "modelpassport/training-manifest@0.1",
  "model_name": "banking77-qwen2.5-0.5b-lora",
  "version": "0.1.0",
  "license": "apache-2.0",
  "method": "lora",
  "base_model": {"id": "Qwen/Qwen2.5-0.5B", "revision": "<commit sha>", "license": "apache-2.0"},
  "teacher_model": null,
  "datasets": [{"id": "PolyAI/banking77", "license": "cc-by-4.0", "split": "train", "rows": 9002}],
  "hyperparameters": {"r": 16, "lora_alpha": 32, "learning_rate": 0.0002, "epochs": 3},
  "evaluation": {"dataset": "PolyAI/banking77", "split": "test", "metrics": {"accuracy": 0.91, "macro_f1": 0.90}},
  "created_at": "2026-12-03T10:00:00Z",
  "created_by": "you@example.com"
}
```

### Policy (`policy.yaml`, optional; defaults to `src/modelpassport/default_policy.yaml`)
```yaml
version: 1
allowed_licenses: [apache-2.0, mit, bsd-3-clause, cc-by-4.0]
rules:
  safe_serialization: error      # error | warning | off
  model_card: warning
  license_declared: error
  license_allowed: error
  base_model_declared: error
  base_model_consistent: error
  upstream_licenses_allowed: error
  dataset_licenses_allowed: error
  evaluation_present: warning
```

## Outputs
| File | Purpose |
|---|---|
| `passport.cdx.json` | CycloneDX 1.6 BOM. The model is `metadata.component` (type `machine-learning-model`) with `modelCard`, `pedigree.ancestors` (base model), hashes and `modelpassport:*` properties (including policy results). Datasets and teacher models are `components` linked through `dependencies`. |
| `passport.md` | Human-readable report: lineage, files, weights, evaluation, policy results. |

## CycloneDX mapping
| Passport fact | CycloneDX field |
|---|---|
| Model name/version | `metadata.component.name` / `.version` |
| Model license | `metadata.component.licenses` (SPDX id when known, otherwise name) |
| Weight file digest | `metadata.component.hashes` (SHA-256 over sorted per-file hashes) |
| Base model | `metadata.component.pedigree.ancestors[]` |
| Task, architecture, approach | `modelCard.modelParameters` |
| Training datasets | `components[type=data]` + `modelCard.modelParameters.datasets[].ref` |
| Metrics | `modelCard.quantitativeAnalysis.performanceMetrics[]` |
| Teacher model | `components[type=machine-learning-model]` + `dependencies` |
| Formats, param counts, policy results | `properties[]` with `modelpassport:` prefix |

## Exit codes
| Code | Meaning |
|---|---|
| 0 | Scan finished, no blocking findings (based on `--fail-on`) |
| 1 | Scan finished, policy failed |
| 2 | Usage error or the scan could not run |
