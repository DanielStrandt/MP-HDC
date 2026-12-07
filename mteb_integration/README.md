# MTEB integration handoff

The model wrapper and its `ModelMeta` entry belong in the MTEB model registry. This repository does not define a second MTEB adapter or duplicate model metadata.

The MTEB PR pins the public Hugging Face artifact and the inference package version. Its wrapper consumes MTEB batches through `AbsEncoder` and returns 2,048 float32 coordinates. The native P1/P2 code contains 2,048 active bits (256 bytes) per text; the dense view preserves the same weighted cosine scores.

Training provenance is unknown and is intentionally absent from the MTEB metadata. No zero-shot claim is made.

