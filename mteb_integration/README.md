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
python -m pip install .\\wsp_native_source
```

Run the dependency-free adapter contract tests:

```powershell
python -m unittest discover -s mteb_integration -p "test_*.py" -v
```

Convert the released checkpoint to the native format first:

```powershell
python -m mp_hdc_inference convert `
  --model .\\FINAL\\encoder.pt `
  --tokenizer .\\FINAL\\tokenizer.json `
  --output .\\model\\mp_hdc_v45.npz
```

Validate the artifact:

```powershell
python mteb_integration\\verify_profile.py .\\model\\mp_hdc_v45.npz
```

## Official MTEB handoff

The draft branch now publishes the converted artifact at
`model_eval/mp_hdc_v45.npz`. The artifact was added in commit
`0c45370` and has SHA-256
`0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f`.
Use the full commit SHA as the immutable revision when preparing the MTEB
registry entry; do not use the mutable branch name.

The eventual MTEB model implementation should:

1. Resolve the immutable public commit to `model_eval/mp_hdc_v45.npz`.
2. Construct `MPHDCEEncoder(model_name, revision, model_path=...)`.
3. Register a `ModelMeta` entry in the MTEB repository.
4. Run `mteb mock-run` and a small smoke benchmark.
5. Run the current compatible English benchmark.
6. Preserve `run_settings.jsonl`, predictions, hashes, and the exact result
   revision.
7. Submit the model implementation PR before the results PR.

The model implementation belongs in MTEB's model registry; this repository
contains the reference adapter and artifact-validation contract.

`model_meta.py` is a deliberately parameterized template for that registry
entry. Fill in the immutable artifact revision, public reference, measured
memory usage, and complete training-dataset list only after the release review.

