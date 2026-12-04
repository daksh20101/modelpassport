# modelpassport

**Give every AI model a passport.** One command inspects a model folder and produces machine-readable evidence of where it came from, what trained it, whether it is safe to load, how well it performs, and whether it meets your organization's policy.

```
$ modelpassport scan ./banking77-adapter
modelpassport 0.1.0: banking77-qwen2.5-0.5b-lora
  files: 6  parameters: 1.10M  unsafe files: 0
  [ok  ] safe_serialization: all weight files use non-executable formats
  [ok  ] base_model_consistent: 3 sources agree on the base model
  [FAIL] dataset_licenses_allowed: dataset licenses not allowed: some/dataset (cc-by-nc-4.0)
  ...
  wrote passport-out/passport.cdx.json
  wrote passport-out/passport.md
policy: FAILED
```

## Why
Companies are moving from renting frontier models to **owning** fine-tuned and distilled open-weight models. Owning a model means answering questions the API vendor used to answer: which base model is this, what data trained it, are we allowed to use it, can it run code when loaded, and can we prove all of that to an auditor? Today the answers are scattered across notebooks, Slack and half-filled model cards.

modelpassport turns them into a **CycloneDX 1.6 ML-BOM** (a standard that security and compliance tools already read), a **Markdown report** for pull requests, and a **pass/fail verdict** for CI.

## What it checks (v0.1)
| Rule | What it catches |
|---|---|
| `safe_serialization` | Pickle-based files (`.bin`, `.pt`, `.ckpt`, ...) that can execute code when loaded |
| `model_card` | Missing or broken `README.md` model card |
| `license_declared` / `license_allowed` | Models with no license, or a license your org doesn't accept |
| `base_model_declared` | Fine-tuned models that don't say what they were built on |
| `base_model_consistent` | `adapter_config.json`, model card and manifest disagreeing about the base model |
| `upstream_licenses_allowed` | Base or teacher models under licenses you don't accept |
| `dataset_licenses_allowed` | Training data under licenses you don't accept (e.g. non-commercial) |
| `evaluation_present` | Models shipped without recorded evaluation results |

It **never loads the weights**: parameter counts and dtypes come from reading safetensors headers directly, so scanning is fast and safe on untrusted models.

## Quickstart
```bash
pip install -e ".[dev]"          # from a clone of this repo
python examples/make_demo_model.py demo-adapter
python examples/make_demo_model.py demo-bad --problems
modelpassport scan demo-adapter  # PASSED
modelpassport scan demo-bad      # FAILED: pickle file, base-model mismatch, non-commercial data
```

Options:
```
modelpassport scan FOLDER [--manifest FILE] [--policy FILE] [--out-dir DIR]
                          [--format json|md|both] [--fail-on error|warning|never]
```
Exit codes: `0` passed, `1` policy failed, `2` could not run.

## The training manifest
Training pipelines write a small `training_manifest.json` next to the model (base model + revision + license, teacher model, datasets + licenses, hyperparameters, evaluation). modelpassport reads it automatically. See `examples/training_manifest.example.json` and `notebooks/01_finetune_banking77_lora.ipynb` for a real one.

## Record evidence during training (Hugging Face)
```python
from modelpassport.integrations.hf import PassportCallback

passport = PassportCallback("my-model", license="apache-2.0", method="lora",
                            base_model={"id": "Qwen/Qwen2.5-0.5B", "revision": "<sha>", "license": "apache-2.0"},
                            datasets=[{"id": "PolyAI/banking77", "license": "cc-by-4.0"}])
trainer = Trainer(..., callbacks=[passport])
trainer.train()
trainer.evaluate(test_set, metric_key_prefix="test")
passport.write(output_dir, evaluation_dataset="PolyAI/banking77")   # writes training_manifest.json
```
Install with `pip install "modelpassport[hf] @ git+https://github.com/daksh20101/modelpassport"`.

## Policies
Rules and allowed licenses live in YAML. Start from `src/modelpassport/default_policy.yaml` or `examples/policy.strict.yaml`, then pass `--policy your_policy.yaml`.

## Docs
- [docs/DESIGN.md](docs/DESIGN.md): architecture, data model, CycloneDX mapping
- [docs/ROADMAP.md](docs/ROADMAP.md): what's next, written as issues

## Status
Early (v0.1). Local folders only. Hugging Face Hub scanning, deep pickle analysis, signing and an eval gate are on the roadmap.

## License
Apache-2.0
