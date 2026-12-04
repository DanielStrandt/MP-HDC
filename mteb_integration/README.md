# MP-HDC MTEB integration

This directory prepares the released MP-HDC runtime for an official MTEB
submission. It is separate from the CPU search SDK.

## Frozen evaluation contract

The adapter uses weights (1, 2, 0, 0, 0) and returns the cosine-equivalent
signed dense representation [P1, P2, P2]:

- P1: 1,024 dimensions
- repeated P2: 2,048 dimensions
- total: 3,072 float32 dimensions
- query token budget: 32
- document token budget: 192

This representation preserves the deployed score:

cosine([P1,P2,P2]) = 1 - 2 * (H(P1) + 2H(P2)) / 3072

The profile is fixed in code. Do not change weights, token limits, prompts,
or preprocessing after inspecting MTEB test results.

## Local setup

Install the runtime from the repository root with:
python -m pip install .\\wsp_native_source

Run the adapter checks with:
python -m unittest discover -s mteb_integration -p "test_*.py" -v

Validate the released artifact with:
python mteb_integration\\verify_profile.py .\\model_eval\\mp_hdc_v45.npz

## Official MTEB handoff

The adapter resolves the public GitHub artifact at an immutable commit,
verifies its SHA-256, and stores it in the local MP-HDC cache. The artifact
details are:

- model name: DanielStrandt/MP-HDC
- immutable revision: b9cee4a0d74f83a3c75e81887d6a2819d924db87
- artifact path: model_eval/mp_hdc_v45.npz
- artifact SHA-256: 0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f

The MTEB registry implementation should:

1. Construct MPHDCEEncoder(model_name, revision) using the pinned revision.
2. Register the model's ModelMeta entry in the MTEB repository.
3. Run mteb mock-run and a representative smoke benchmark.
4. Run the compatible English benchmark using the official evaluator.
5. Preserve run settings, predictions, hashes, and the exact result revision.
6. Submit the model implementation PR before the results PR.

The model implementation belongs in MTEB's model registry; this repository
contains the reference adapter and artifact-validation contract.
