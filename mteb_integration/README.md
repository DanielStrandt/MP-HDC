# MP-HDC MTEB integration

This directory prepares the released MP-HDC runtime for an official MTEB
submission. It is intentionally separate from the CPU search SDK and does not
change trained weights.

## Frozen evaluation contract

The MTEB adapter uses the released active profile:

`weights=(1, 2, 0, 0, 0)`

The runtime returns the cosine-equivalent signed dense representation
`[P1, P2, P2]`:

- 1,024 dimensions for P1
- 2,048 dimensions for the repeated P2 plane
- 3,072 total dimensions
- contiguous float32 output
- unit-normalized vectors
- query token budget from the checkpoint
- document token budget from the checkpoint

This representation preserves the deployed score because:

`cosine([P1,P2,P2]) = 1 - 2 * (H(P1) + 2H(P2)) / 3072`

The profile is fixed in code. Do not change weights, token limits, prompts,
or preprocessing after inspecting MTEB test results.

## Local setup

From the repository root:

```powershell
python -m pip install .\wsp_native_source
```

Run the dependency-free adapter contract tests:

```powershell
python -m unittest discover -s mteb_integration -p "test_*.py" -v
```

Convert the released checkpoint to the native format first:

```powershell
python -m mp_hdc_inference convert `
  --model .\FINAL\encoder.pt `
  --tokenizer .\FINAL\tokenizer.json `
  --output .\model\mp_hdc_v45.npz
```

Validate the artifact:

```powershell
python mteb_integration\verify_profile.py .\model\mp_hdc_v45.npz
```

## Official MTEB handoff

The adapter resolves the public GitHub artifact when `model_path` is omitted.
It downloads `model_eval/mp_hdc_v45.npz` from the pinned commit, verifies its
SHA-256, and stores it in the local MP-HDC cache. A caller can still pass
`model_path` when evaluating a local copy.

Use these registry values for the artifact release:

- model name: `DanielStrandt/MP-HDC`
- immutable artifact revision: `b9cee4a0d74f83a3c75e81887d6a2819d924db87`
- artifact path: `model_eval/mp_hdc_v45.npz`
- artifact SHA-256: `0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f`

The candidate `ModelMeta` in `model_meta.py` pins the model artifact, report,
citation, training-code source, and 60 MB FP32 parameter-based memory estimate.
It sets `training_datasets=None` and `public_training_data=None` until the
source data and MTEB contamination mapping are audited; an empty dataset set
would incorrectly claim no MTEB overlap. The model artifact license remains
`cc-by-nc-nd-4.0`. MTEB 2.27.33 reports that license as non-open, and its
noncommercial/no-derivatives terms remain in force.

The MTEB registry PR must also add the model's optional dependency group to
MTEB's `pyproject.toml`, because the loader imports the public
`mp-hdc-inference` runtime at model initialization:

```toml
[project.optional-dependencies]
mp-hdc = [
  "mp-hdc-inference @ git+https://github.com/DanielStrandt/MP-HDC.git@666738f9bc51c17c362f470348868c0cee291c22#subdirectory=wsp_native_source",
]
```

The candidate metadata declares `extra_requirements_groups=["mp-hdc"]` so
MTEB's documented optional-dependency installation path can load the adapter
in a clean environment.

The registry entry should then:

1. Construct `MPHDCEEncoder(model_name, revision)`; no mutable branch name is used.
2. Register a `ModelMeta` entry in the MTEB repository.
3. Run `mteb mock-run` and a small smoke benchmark.
4. Run the current compatible English benchmark.
5. Preserve `run_settings.jsonl`, predictions, hashes, and the exact result
   revision.
6. Submit the model implementation PR before the results PR.

The model implementation belongs in MTEB's model registry; this repository
contains the reference adapter and artifact-validation contract.
