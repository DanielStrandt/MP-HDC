# MP-HDC V4.5 Model Card

## Summary

MP-HDC V4.5 is a compact, attention-free text embedding model for semantic matching and document retrieval on CPUs. It produces five 1,024-bit binary planes per input. A complete representation is 640 bytes; the reported retrieval profile uses two planes, P1 and P2, with weighted Hamming distance.

MP-HDC is designed for local search where compact indexes, predictable CPU operation, and low query latency matter. The included technical report provides the complete architecture discussion, benchmark tables, and methodology.

## Intended uses

- Local semantic search over documents, notes, records, and knowledge bases.
- First-stage retrieval for an application that applies its own downstream reranking or answer generation.
- Offline or privacy-conscious applications that benefit from local CPU inference.
- Research on binary embeddings, hyperdimensional computing, and efficient retrieval.

## Model and retrieval design

The model has two learned feature paths:

1. A token-semantic path emits P2, which supports lexical and token-level meaning.
2. A local context path emits P1, P3, P4, and P5 from token roles plus adjacent and skip bindings.

The V4.5 evaluation profile uses:

```text
D(query, document) = H(P1q, P1d) + 2 x H(P2q, P2d)
```

`H` is Hamming distance. Lower distance indicates greater similarity. The model supports exact scanning of the active two-plane code and progressive retrieval that first scans P1, then reranks a candidate shortlist with P1 and P2.

## Artifact compatibility

The V4.5 `encoder.pt` checkpoint and its `tokenizer.json` are a matched pair. Do not substitute a tokenizer with the same vocabulary size: token IDs and special-token settings must match exactly.

The frozen checkpoint recorded in the technical report has this SHA-256 value:

```text
7836d030dd5993a69ad707afeb8e1e5b77ea4ecc495648f770e39d965cefbfc3
```

Converted native `.npz` artifacts must be generated from that paired checkpoint and tokenizer. Re-encode a corpus whenever the model weights or retrieval configuration changes.

## Evaluation snapshot

The technical report evaluates the frozen V4.5 checkpoint on 21 selected English MTEB v1 tasks and on CPU retrieval benchmarks for SciFact, NFCorpus, and FiQA. It includes the complete quality scorecard, latency distributions, baseline configurations, and evaluation protocol.

On the reported Intel Core i7-11700, one configured CPU thread, and exact search:

| Corpus | Documents | MP-HDC median latency | MP-HDC nDCG@10 |
| --- | ---: | ---: | ---: |
| SciFact | 5,183 | 0.438 ms | 55.24 |
| NFCorpus | 3,633 | 0.368 ms | 26.80 |
| FiQA | 57,638 | 2.164 ms | 17.40 |

The benchmark timing covers warm-index query processing: tokenization, encoding, search, and rank selection. The technical report records the rest of the benchmark protocol and the full baseline results.

## License intent

The planned model-weight license is CC BY-NC-ND 4.0. It permits non-commercial use and sharing of unmodified artifacts with attribution. It prohibits commercial use and sharing derivative model artifacts, including fine-tunes and converted or quantized weight files, unless separately authorized in writing.

The source code, model artifacts, and documentation will carry separate licenses. Review the final license files and required third-party notices before use or redistribution.

## Citation

For research use, cite the MP-HDC V4.5 Technical Report included in this repository. A `CITATION.cff` file will accompany the public release.
