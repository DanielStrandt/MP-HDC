# MP-HDC

> **Fast local semantic search with compact binary embeddings.**

MP-HDC is an attention-free embedding model for CPU-based semantic matching and local document search. It turns text into compact binary embeddings, then ranks documents with bitwise distance instead of a dense-vector index.

The practical result is a model for applications that need semantic retrieval on ordinary CPU hardware: an offline knowledge-base search tool, a desktop document explorer, an embedded search feature, or a cost-sensitive retrieval stage. Its strength is a specific performance envelope: small binary representations, local deployment, and fast search.

The current release is **MP-HDC V4.5 Developer Preview**. It is intended for local evaluation, experimentation, and integration work.

## Why MP-HDC

- **CPU-first:** no GPU is required for local CPU inference or binary search.
- **Compact:** the active retrieval embedding is **256 bytes per document** - six times smaller than a 384-dimensional MiniLM FP32 vector.
- **Fast retrieval:** exact and progressive binary search are built into the runtime.
- **Two retrieval modes:** use exact search for full ranking or progressive search with a configurable candidate budget for lower latency.
- **No transformer attention:** encoding work grows linearly with token count at fixed feature width.

### What “semantic search” means here

Keyword search finds the same words. Semantic search aims to find the same idea even when the wording differs. For example, a query about inflation and interest rates should retrieve a document about monetary policy, even if it does not repeat the query exactly.

MP-HDC represents each document with five 1,024-bit planes. Its reported V4.5 retrieval profile compares two of those planes using weighted Hamming distance. That makes indexing and ranking a bitwise operation, while the learned encoder supplies the semantic signal.

## Reported results

The V4.5 technical report measured the final frozen checkpoint on an Intel Core i7-11700 with one configured CPU thread. Its production table reports **0.438 ms** median end-to-end latency and **55.24 nDCG@10** for exact retrieval on SciFact (5,183 documents). On FiQA (57,638 documents), a 500-candidate progressive profile reports **1.415 ms** median latency and **17.03 nDCG@10**.

See the [technical report](FINAL/MP-HDC_V4.5_Technical_Report_Authored%20%282%29.pdf) for the complete benchmark methodology and scorecards.

### Reported performance

The table below compares median end-to-end latency from the production benchmark. Timing includes tokenization, encoding, search, and top-10 selection on an Intel Core i7-11700 with one configured CPU thread.

| Corpus | MP-HDC V4.5 | MiniLM ONNX INT8 | Reported speedup |
| --- | ---: | ---: | ---: |
| SciFact, 5,183 documents | **0.438 ms** | 3.121 ms | **7.1x** |
| NFCorpus, 3,633 documents | **0.368 ms** | 1.546 ms | **4.2x** |
| FiQA, 57,638 documents | **2.164 ms** | 6.296 ms | **2.9x** |

The MP-HDC CPU runtime was faster than the reported MiniLM ONNX INT8 configuration on all three tested collections. On FiQA, a 500-candidate progressive profile reduced median latency to **1.415 ms** while retaining **17.03 nDCG@10** in the reported evaluation.

### Reported semantic quality

Across eight selected STS tasks, V4.5 achieved a mean correlation score of **77.16**. It exceeded both Potion 8M and Potion 32M on all eight tasks, with a reported mean gain of **4.23 points** over Potion 8M and **3.30 points** over Potion 32M. The technical report contains the complete 21-task scorecard and retrieval tables.

### Reported retrieval quality

On the article’s six selected retrieval benchmarks, MP-HDC V4.5 scored above Potion 8M on **five of six** tasks. Its mean nDCG@10 was **37.87**, compared with **37.74** for Potion 8M. nDCG@10 measures how well judged-relevant documents appear near the top of search results; higher is better.

| Retrieval benchmark | MP-HDC V4.5 | Potion 8M | Potion 32M |
| --- | ---: | ---: | ---: |
| SciFact | **55.31** | 50.64 | 56.20 |
| NFCorpus | **26.76** | 24.27 | 27.16 |
| SCIDOCS | **14.84** | 12.39 | 13.59 |
| FiQA | **17.38** | 16.62 | 17.98 |
| Quora | **81.00** | 80.60 | 82.01 |
| ArguAna | 31.96 | **41.96** | 42.86 |

The result is a compact retrieval model that pairs strong semantic matching with bitwise search. See the technical report for the full scorecard, benchmark protocol, and latency tables.

| Representation | Size per document |
| --- | ---: |
| **MP-HDC active retrieval embedding: P1 + P2** | **256 bytes** |
| MiniLM FP32, 384 dimensions | 1,536 bytes |

## Quick start

### 1. Install the local inference package

```powershell
git clone https://github.com/DanielStrandt/MP-HDC.git
cd MP-HDC
python -m pip install .\wsp_native_source
```

For checkpoint conversion, install the optional PyTorch dependency in the same environment:

```powershell
python -m pip install .\wsp_native_source[pt]
```

### 2. Convert the released checkpoint once

Download the V4.5 checkpoint and its matching `tokenizer.json` from the project release, then convert the checkpoint to the CPU runtime format:

```powershell
python -m mp_hdc_inference convert --model .\model\encoder.pt --output .\model\mp_hdc_v45.npz
```

Conversion validates CPU-runtime and PyTorch inference on a set of probes. The resulting `.npz` contains the inference tables, configuration, and exact tokenizer, so local search does not require PyTorch.

### 3. Search documents locally

```python
from mp_hdc_inference import BinaryIndex, HDCEncoder

encoder = HDCEncoder.load("model/mp_hdc_v45.npz")
documents = [
    "Central banks can raise interest rates to reduce inflation.",
    "Positive-reinforcement techniques for dog training.",
    "An introduction to monetary policy and price stability.",
]

index = BinaryIndex.from_texts(encoder, documents)
hits = index.search("How does inflation affect interest rates?", k=2)

for hit in hits:
    print(hit)
```

## Official MTEB integration

The `mteb_integration/` directory contains the reference adapter and artifact contract for an official MTEB submission. It freezes the deployed active profile to `weights=(1,2,0,0,0)` and exposes the cosine-equivalent 3,072-dimensional representation `[P1, P2, P2]`. Run its dependency-free contract tests before starting an official benchmark; the model implementation and result submissions still require review in the MTEB repositories.

See [the MTEB integration guide](mteb_integration/README.md) for the handoff workflow.

## Retrieval modes

MP-HDC produces five binary planes. The V4.5 retrieval profile scores P1 and P2 using this fixed distance:

```text
D(query, document) = H(P1q, P1d) + 2 x H(P2q, P2d)
```

`H` is Hamming distance: smaller values mean more similar embeddings. The runtime supports two ways to search this representation:

| Mode | How it works | When to use it |
| --- | --- | --- |
| Exact | Searches the complete active P1 + P2 code for every document. | Evaluation, smaller corpora, and maximum ranking fidelity. |
| Progressive | Searches P1 to create a candidate shortlist, then reranks candidates with P1 + P2. | Large local collections where latency matters. |

Progressive search gives applications a configurable latency and ranking budget. Choose the candidate count that best fits the target collection and response-time goal.

```python
# Exact search
exact_hits = index.search("monetary policy", k=10, mode="exact")

# Faster progressive scan followed by two-plane reranking
fast_hits = index.search(
    "monetary policy", k=10, mode="progressive", candidates=500
)
```

## Architecture

MP-HDC combines two learned paths before thresholding outputs into binary planes:

```text
Text
  |
Tokenizer -> learned token embeddings
  |                    |
  |                    +-> token-semantic path -> P2
  |
  +-> local context binding -> P1, P3, P4, P5
                                  |
                         sign threshold
                                  |
                     five 1,024-bit planes
                                  |
              exact or progressive binary search
```

P2 captures token-semantic information. P1, P3, P4, and P5 are generated from local contextual features. The reported V4.5 profile uses P1 and P2 for search while retaining all five planes in the exported representation.

This division is deliberate. The token-semantic path protects lexical meaning, while local binding features add order and neighborhood information. The model avoids the pairwise token interactions used by transformer attention, which is part of why its CPU encoding path stays compact.

## Contents

| Path | Purpose |
| --- | --- |
| `wsp_native_source/` | Installable CPU inference runtime and binary index. |
| `FINAL/encoder.pt` | Frozen V4.5 PyTorch checkpoint. |
| `FINAL/tokenizer.json` | Required tokenizer for the checkpoint. |
| `FINAL/mp_hdc_v45_relational.py` | V4.5 training and distillation source. |
| `FINAL/mp_hdc_v41_native.py` | Earlier architecture and training source. |
| `FINAL/MP-HDC_V4.5_Technical_Report_Authored (2).pdf` | Architecture, benchmarks, methodology, and complete scorecards. |

The checkpoint and tokenizer must stay paired. A tokenizer with the same vocabulary size is not necessarily compatible with the model.

## Reproducibility

Each released model artifact should include a SHA-256 checksum. The frozen V4.5 checkpoint used in the technical report is:

```text
7836d030dd5993a69ad707afeb8e1e5b77ea4ecc495648f770e39d965cefbfc3
```

Verify a downloaded file on Windows:

```powershell
Get-FileHash -Algorithm SHA256 .\model\encoder.pt
```

Benchmark replication requires the matching checkpoint, tokenizer, corpus versions, baseline versions, and thread settings. The technical report records the current protocol and version details.

Read [MODEL_CARD.md](MODEL_CARD.md) for intended use, evaluation scope, and model artifact boundaries.

## Citation

If you use MP-HDC in research, please cite the technical report. A `CITATION.cff` file will be included with the first public release.

## Status and roadmap

MP-HDC is a developer preview. Planned repository milestones include:

1. Published release assets for the CPU runtime, checkpoint, tokenizer, and checksums.
2. A complete benchmark runner with raw result files.
3. A browser-based local-search demo.
4. Python integrations and examples for JSONL and RAG-style retrieval.
5. Expanded validation on new corpora, longer inputs, and larger indexes.

## License

MP-HDC uses separate terms for source code, model artifacts, and documentation:

- **Code:** PolyForm Noncommercial 1.0.0.
- **Model weights and tokenizer:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0).
- **Technical report and documentation:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

The weight license permits non-commercial use and verbatim sharing with attribution. Commercial use and distribution of derivative model artifacts require prior written permission. Read [LICENSES.md](LICENSES.md) for the complete repository license map and commercial licensing contact.
