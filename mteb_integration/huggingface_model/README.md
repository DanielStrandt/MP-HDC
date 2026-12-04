---
license: cc-by-nc-nd-4.0
library_name: mp-hdc-inference
pipeline_tag: sentence-similarity
language:
  - en
tags:
  - mteb
  - binary-embeddings
  - semantic-similarity
---

# MP-HDC

MP-HDC is a text embedding model. This repository contains the pinned V4.5 inference artifact used for the P1/P2 MTEB evaluation.

## Representation

The native P1/P2 code contains 2,048 bits (256 bytes) per text. The MTEB adapter exposes 2,048 float32 coordinates so it can use MTEB's dense-vector interface; cosine similarity preserves the weighted P1/P2 geometry. P3, P4, and P5 are not used by this profile.

## Use

Install the published inference package and load this repository at a pinned revision with the MTEB model wrapper. The model repository contains the converted inference artifact and this card; it does not contain a training module.

## Evaluation

The reported MTEB(eng, v2) evaluation used the standard MTEB evaluator and task scorers. It completed 41 of 41 tasks on an NVIDIA A100-SXM4-80GB. See the project repository for the run manifest and result files.

## License

The model artifact is licensed under CC BY-NC-ND 4.0. The inference package source has a separate license. Review the applicable terms before use.

