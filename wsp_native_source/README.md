# MP-HDC inference SDK (0.1.0)

Standalone V4.1--V4.4 model architecture and CPU inference runtime. Extracted from the supplied V4.4 training source and matched to the public benchmark's integer encoder and P1+2*P2 scoring profile. No training code, teacher, datasets, model downloads, TensorFlow, Transformers, or MTEB required. This package does not contain trained weights or a tokenizer. This is a local developer preview, not a published PyPI release or a certification of commercial licensing.

## Which files to use

Use the original **unfolded** training checkpoint for weight-space programming, and the **latest exported** encoder for matching the measured deployment configuration. Keep the 460K original untouched.

```
E:\downloads\mp_hdc_v41_native_run\checkpoint.pt       # 460K, original tensor coordinates
E:\downloads\mp_hdc_v41_native_run\encoder_latest.pt   # 460K, folded inference export
E:\downloads\mp_hdc_v41_native_run\tokenizer.json       # required exact token-to-row mapping
E:\downloads\mp_hdc_v44_strengths_run\encoder.pt        # best V4.4 (3K)
```

These filenames are from the training logs, not a live inspection of your drive. The `.pt` contains tensors and architecture metadata, not the tokenizer. The original `tokenizer.json` MUST accompany it. A different tokenizer with the same number of rows is not interchangeable. Older exports lack a tokenizer hash, so only vocabulary size and special IDs can be checked against them. Preserve the tokenizer from the exact training run.

## Install on Windows

Use the existing Python 3.10 or benchmark environment that has working PyTorch if loading a PT directly. Install the local wheel (or extract the source zip and install that directory). The wheel is pure Python; optional dependencies are platform-specific.

```powershell
python -m pip install .\mp_hdc_inference-0.1.0-py3-none-any.whl
```

Optional native FAISS search (NumPy search works without it):

```powershell
python -m pip install faiss-cpu
```

For a clean environment without PyTorch, install the same wheel and load a converted NPZ, not a PT. The runtime requires NumPy, tokenizers and threadpoolctl. `pip` may need network access to install those dependencies; inference does not.

If you use a completely clean environment for PT conversion, install a compatible PyTorch >=2.5 build separately. Do not replace your CUDA training environment's Torch build just to use this CPU package.

## Direct model inspection / weight-space editing

The standalone `mp_hdc_model.py` contains `ModelConfig`, `MPHDC`, `ContextMixer`, `binary_ste`, `pack_bits`, `tokenize`, `load_model`, `load_tokenizer`, and `save_encoder`. Only NumPy and PyTorch are required to inspect weights; tokenizers is needed to encode/export. It strictly loads the existing tensor names. It also includes the historical legacy architecture, but the packaged integer runtime supports only `hdc_native`.

```powershell
python mp_hdc_model.py inspect "E:\downloads\mp_hdc_v41_native_run\checkpoint.pt"
```

Python API for Codex:

```python
from pathlib import Path
import torch
from mp_hdc_model import load_model, load_tokenizer, tokenize, save_encoder

root = Path(r'E:\downloads\mp_hdc_v41_native_run')
model, info = load_model(root / 'checkpoint.pt', hash_file=True)
tok = load_tokenizer(root / 'tokenizer.json', model.cfg)
for name, tensor in model.named_parameters():
    print(name, tuple(tensor.shape))
with torch.inference_mode():
    logits = model(tokenize(tok, ['semantic search'], info.query_len))
# Experiment in a separate process / checkpoint. For example, obtain a
# tensor reference for inspecting the first contextual plane's bias:
p1_bias = model.head.bias[:model.cfg.cells]
# Apply your reviewed weight transformation here, if any, under no_grad.
# Save a model-only candidate (no optimizer, scheduler, or RNG state).
save_encoder(model, r'E:\downloads\mp_hdc_v45_wsp_run\encoder.pt', info,
             root / 'tokenizer.json')
```

The example does not alter weights. `save_encoder` copies the original tokenizer, preserves token limits and refuses to overwrite the source or an existing output by default. For weight arithmetic, do NOT mix a folded exported encoder (`anchor_mix=0`) with the raw training checkpoint (`anchor_mix` may be nonzero). `fold=True` is optional when exporting, not default. If you change weights, rebuild the deployment artifact and re-encode corpus documents.

## Native inference (no Torch needed after conversion)

First convert the already-benchmarked exported 460K encoder in your PyTorch environment. Conversion checks native/eager logits and sign agreement on a small set of probes using both original token limits. It refuses conversion if the original parity tolerances fail. Outputs are uncompressed NPZ with numeric arrays, JSON metadata and the exact tokenizer embedded; `allow_pickle=False` on load. Original weights are untouched.

```powershell
python -m mp_hdc_inference convert --model "E:\downloads\mp_hdc_v41_native_run\encoder_latest.pt" --output "E:\downloads\hdc_460k.npz"
```

```powershell
python -m mp_hdc_inference inspect --model "E:\downloads\hdc_460k.npz"
```

```powershell
python -m mp_hdc_inference compare --model "E:\downloads\hdc_460k.npz" --query "How does inflation affect interest rates?" --text "Monetary policy and inflation" "An introduction to dog training" "Central bank interest rate decisions"
```

The library accepts an original PT directly, with Torch available:

```python
from mp_hdc_inference import HDCEncoder
encoder = HDCEncoder.load(r'E:\downloads\mp_hdc_v41_native_run\encoder_latest.pt')
# Or, after conversion, the Torch-free native runtime:
encoder = HDCEncoder.load(r'E:\downloads\hdc_460k.npz')
q = encoder.encode_packed(['How does inflation affect interest rates?'], role='query')
d = encoder.encode_packed(['Central bank monetary policy', 'Dog training'], role='document')
print(q.shape, q.dtype)  # (1, 640), uint8 at 1024 cells
print(encoder.compare('How does inflation affect interest rates?',
                      ['Central bank monetary policy', 'Dog training']))
# Dense vectors for interoperability with cosine-based frameworks:
v = encoder.encode(['Central bank monetary policy', 'Dog training'])
print(v.shape)  # (2, 3072) at the default weighted profile
```

Inputs can be a string, list of strings, or dictionaries with `title` and `text`. Outputs are always batched NumPy arrays, including one text and empty batches. `role='query'` uses the checkpoint's query limit; document/general/passage roles use its passage limit. No added special tokens; the original 16,000 character cap and truncate-before-UNK-removal policy are preserved. Title+text concatenation matches the public benchmark. `encode_logits` exposes continuous logits for diagnostics, not the benchmarked binary representation. `weights=(1,2,0,0,0)` is default; explicitly set `(1,1,1,1,1)` to include all five planes. Do not choose weights on public test results.

For low single-query latency, set BLAS limits once when the process starts. CLI uses one thread by default; library calls do not change global thread settings. FAISS thread count is separate.

```python
from threadpoolctl import threadpool_limits
from mp_hdc_inference import HDCEncoder, BinaryIndex
with threadpool_limits(limits=1):
    encoder = HDCEncoder.load(r'E:\downloads\hdc_460k.npz')
    index = BinaryIndex.from_texts(encoder,
        ['Central bank monetary policy', 'Dog training', 'Inflation and interest rates'],
        ids=['doc-1', 'doc-2', 'doc-3'], backend='auto')
    index.prepare('exact')
    print(index.search('interest rates', k=2))
    index.prepare('progressive')
    print(index.search('interest rates', k=2, mode='progressive', candidates=1000))
    index.save('my_corpus.npz')
    restored = BinaryIndex.load('my_corpus.npz', encoder=encoder)
    print(restored.search('interest rates', k=2))
```

To set FAISS threads when using it directly: `import faiss; faiss.omp_set_num_threads(1)`. Index rows are immutable during search. Build/prepare an index once rather than on each query. Document text is not persisted by the index; use IDs to look it up in your application's document store. Code-only indexes can be searched with `search_code`; text queries require a matching model fingerprint. Saved NPZ indexes store codes and IDs, not serialized platform-specific FAISS state. They rebuild native indexes lazily. Index construction/CLI JSONL loading is in memory, not a distributed or disk-backed ANN database.

JSONL CLI usage (one record per line: `{"id":"doc-1","title":"...","text":"..."}`):

```powershell
python -m mp_hdc_inference index --model hdc_460k.npz --documents documents.jsonl --output my_corpus.npz
```

```powershell
python -m mp_hdc_inference search --model hdc_460k.npz --index my_corpus.npz --query "interest rates" --k 10 --mode progressive --candidates 1000
```

## Binary format and score

- Five plane-major contiguous blocks, 1,024 bits per plane at the original configuration, little bit order within each byte. `logit >= 0` maps to bit 1. Each plane is 128 bytes; the complete code is 640 bytes.
- P2 = lexical projection. P1/P3/P4/P5 = contextual projection with fixed role vectors, adjacent and skip binding. Original checkpoints may contain an unfurled P1 anchor residual.
- Default weighted distance: `d = Hamming(P1q,P1d) + 2*Hamming(P2q,P2d)`. Score = `1 - 2*d/3072` (range [-1,1]); it is not a probability. Weighted dense embeddings repeat each active plane `w` times and scale every signed bit by `sqrt(1/(cells*sum(w)))`, so ordinary cosine/dot products equal the same score up to floating-point rounding.
- Exact NumPy search scans packed codes. Exact FAISS search repeats P2 twice in a 384-byte-per-document internal search code. Progressive FAISS scans 128-byte P1 and reranks the candidate rows against their full codes. Both paths keep all original codes in memory. Index bytes reported exclude ID/metadata/allocation overhead. No claim of a physically 256-byte-only index or two-plane-only inference kernel.
- Progressive search can miss exact top results; defaults to 1000 candidates, never fewer than k. Exact NumPy ties resolve by corpus row. FAISS may choose different rows at a tied boundary. Never interpret candidate recovery as relevance recall.
- Native lookup quantization is fixed scale 64, rounded and clamped to [-127,127]. The artifact precomputes two int8 token lookup tables; it is not an all-integer network (pooled projections and normalization remain FP32). All original planes are computed.
- Hash of native arrays, tokenizer, config and token budgets binds the index to the encoder. Saved artifacts detect accidental fingerprint mismatch; this is not a signature or a security guarantee. Use trusted model files. Never use unrestricted pickle loading.

## Tests and limitations

Run the source tests from the extracted archive:

```powershell
python -m unittest discover -s tests -v
```

The tests exercise synthetic checkpoint loading, native/eager parity, folded and raw export, NPZ round trips, weighted Hamming/cosine equivalence, search correctness, exclusions and index/model mismatch protection. FAISS tests run if installed. A full-size synthetic architecture test checks the 15,023,616-parameter configuration. Actual Windows checkpoint parity is checked by `convert`/`inspect` when loading PT. Native and eager floating-point rounding may change rare near-zero sign bits, and batch/BLAS variations can introduce ties; the startup probes are not exhaustive. Re-run the public benchmark on the actual trained model for new accuracy/speed claims. This release does not change trained weights or claim a new measured speed improvement.

Use `python -m mp_hdc_inference latency --model hdc_460k.npz --text "some realistic query" --repeats 300` for a warm encoding-only measurement, not a substitute for the public test suite. The standalone benchmark module remains separate; it accepts exported PT files, not this new NPZ format.

The original weights are subject to their training-data/model licenses (including research-restricted sources noted in the training logs). Packaging does not resolve those restrictions. No new license for the original trained model is asserted here.

