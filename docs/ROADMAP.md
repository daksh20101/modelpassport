# Roadmap

v0.1 is deliberately small: it scans local folders and proves the idea end to end. Everything below is written as an issue for you to build. Each one teaches a specific skill and makes the product more useful.

## How to work through these
- One branch and one pull request per issue, even though it's your own repo. PR history is part of your portfolio.
- Write the test first, then the code. Every rule should have a test that fails without it.
- Keep a short `DEVLOG.md`: what you tried, what broke, what you learned. It becomes your blog post and your interview stories.
- Run `pytest -q` before every push; CI runs it on Python 3.10–3.13.

## Plan for the next 12 weeks
| Weeks | Issues | Outcome |
|---|---|---|
| 1 | Notebook 01, MP-1, MP-2 | Your first owned model, scanned by your own tool, repo public |
| 2–3 | MP-10, MP-11, Notebook 02 (distillation) | Evidence is captured automatically during training |
| 4–5 | MP-3 | Scan any public model on the Hub without downloading it |
| 6 | MP-4 | Tell dangerous pickles from benign ones |
| 7 | MP-5, MP-7 | Real license reasoning; runs on every PR |
| 8–9 | MP-6 | Model-swap release gate (the seed of the bigger product) |
| 10 | MP-9 (+ MP-8 if time) | Governance-framework coverage; signed passports |
| 11–12 | MP-12, write-up | On PyPI, blog post, feedback from 10 practitioners |

---

### MP-1 · Publish the repo (S)
**Why:** shipping in public is the point.
**Do:** create `github.com/<you>/modelpassport` (public). Pick **Apache-2.0** in GitHub's license picker so it adds the official text. Push, confirm CI is green, tag `v0.1.0`.
**Done when:** CI badge is green and the README renders with the demo commands working from a fresh clone.

### MP-2 · Scan your week-1 adapter and fix what breaks (S)
**Why:** real models are messier than test fixtures.
**Do:** run Notebook 01, download the adapter, run `modelpassport scan`. Anything surprising (duplicate metrics, odd file kinds, tokenizer files classified as "other") becomes a small fix with a test.
**Done when:** your real adapter passes and the report reads cleanly. Commit the generated `passport.md` (not the weights) under `examples/`.

### MP-3 · Scan models on the Hugging Face Hub without downloading weights (M)
**Why:** most models people evaluate aren't on their laptop yet.
**Learn:** the Hub API, HTTP range requests, caching, mocking the network in tests.
**Do:** `modelpassport scan hf:Qwen/Qwen2.5-0.5B`. List files with sizes and LFS SHA-256 via `HfApi().model_info(repo_id, files_metadata=True)`. Download only small files (`config.json`, `README.md`, `adapter_config.json`). Read each safetensors header with two range requests (`bytes=0-7`, then the header).
**Hint:** `huggingface_hub` has `get_safetensors_metadata`. Build your own range-request version first to learn how it works, then compare.
**Done when:** a 7B model scans in under 10 seconds with no weight download, and tests run offline with mocked responses.

### MP-4 · Deep pickle scanning (M)
**Why:** "all pickles are unsafe" is noisy. A PyTorch checkpoint that only rebuilds tensors is different from one that imports `os.system`.
**Learn:** how pickle attacks work; reading bytecode without executing it.
**Do:** use `pickletools.genops` to walk opcodes and collect imported globals (`GLOBAL`, `STACK_GLOBAL`). Handle PyTorch's zip format (`*/data.pkl` inside the archive). Classify: known-safe globals (torch tensor rebuild functions, collections.OrderedDict) → `warn`; anything else (os, subprocess, builtins.eval/exec, socket, ...) → `fail` with the list.
**Prior art to study, not copy:** picklescan, modelscan.
**Done when:** the report lists imported globals per pickle file, and a test pickle that imports `os.system` (built, never loaded) fails.

### MP-5 · License intelligence (M)
**Why:** real policies are about categories and obligations, not exact strings.
**Learn:** SPDX identifiers and expressions, and license obligations (attribution, share-alike, non-commercial, custom model licenses like Llama or Gemma).
**Do:** map licenses to categories (permissive, weak copyleft, strong copyleft, non-commercial, custom-model, unknown). Parse simple SPDX expressions (`Apache-2.0 OR MIT`). Let policies deny by category (`deny_categories: [non-commercial]`) and list obligations in the report (e.g. "CC-BY-4.0 data: attribution required").
**Done when:** the policy can say "no non-commercial anything" in one line, and the report shows obligations.

### MP-6 · Model-swap release gate (M), the bridge to the bigger product
**Why:** the riskiest moment in owning a model is replacing it.
**Do:** `modelpassport compare OLD NEW --metric accuracy --max-drop 0.01`. Compare two folders or passports. Fail on metric regression beyond the threshold. Flag changed base model, changed datasets, new unsafe files, or a license change. Write `compare.md`.
**Done when:** CI can block a PR that swaps in a worse or riskier model, with a readable explanation.

### MP-7 · GitHub Action (M)
**Do:** add a composite `action.yml` so others can write `uses: <you>/modelpassport@v0` with `path:` and `policy:` inputs. Upload the passport as an artifact and post `passport.md` as a PR comment.
**Done when:** a sample repo uses the Action and gets a comment on a PR.

### MP-8 · Signed passports (L)
**Why:** a passport anyone can edit isn't evidence.
**Learn:** Sigstore keyless signing, OpenSSF model signing.
**Do:** `modelpassport sign passport.cdx.json` and `modelpassport verify FOLDER passport.cdx.json`. Verify re-hashes every file and checks the signature.
**Done when:** editing one byte of a weight file makes `verify` fail.

### MP-9 · Governance-framework coverage (M)
**Why:** this is what a compliance team actually asks for.
**Learn:** NIST AI RMF and the EU AI Act's technical documentation requirements (Annex IV).
**Do:** write a YAML mapping from passport facts to documentation items (intended purpose, training data provenance, evaluation, cybersecurity measures, and so on). Add a "Documentation coverage" section listing what's covered, what's missing, and where the evidence lives.
**Done when:** the report shows a coverage percentage with gaps listed. Keep it factual; it's an aid, not legal advice.

### MP-10 · Capture evidence automatically during training (M)
**Why:** evidence people have to write by hand won't get written. This is the core product insight.
**Do:** add a Hugging Face `TrainerCallback` (`modelpassport.integrations.hf.PassportCallback`) that records base model and revision, dataset ids and revisions, hyperparameters, final eval metrics and environment, then writes `training_manifest.json` on save.
**Done when:** Notebook 01 can replace its hand-written manifest cell with one callback line.

### MP-11 · Manifest v0.2 + JSON Schema (S)
**Do:** add an `environment` block (GPU, library versions, training time) and publish `schemas/training-manifest-0.2.json`. Validate manifests against it and report problems in the passport.
**Done when:** invalid manifests produce precise error messages.

### MP-12 · Publish to PyPI (S)
**Do:** set up trusted publishing from GitHub Actions on tags, then publish `modelpassport` to PyPI.
**Done when:** `pip install modelpassport` works on a clean machine.

---

## Later: toward the bigger product
Once MP-6 and MP-10 exist, you have the pieces of the self-hosted, governed model-improvement loop: capture production failures → build eval and training sets → retrain → gate with `compare` → ship with a signed passport. Notebook 02 (distill a larger open teacher into your small model) is the first step there.
