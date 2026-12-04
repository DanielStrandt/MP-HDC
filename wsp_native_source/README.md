# MP-HDC inference runtime

This package provides inference support for MP-HDC, including the pinned P1/P2 adapter used by the MTEB implementation. It contains no training module. Model artifacts are downloaded separately and are not bundled into the wheel.

## Install

```bash
pip install "mp-hdc-inference[torch]==0.2.0"
```

The `torch` extra enables GPU inference. CPU inference uses NumPy and the Rust tokenizer package.

## P1/P2 MTEB adapter

```python
from mp_hdc_inference.mteb_runtime import P1P2Encoder

model = P1P2Encoder(
    "nilmeruo/MP-HDC",
    revision="5604c71bf79e6ba5eee951bb0b3f9f1c3e593356",
    device="cuda",  # or "cpu" / "auto"
)
query_vectors = model.encode_queries(["How does monetary policy affect inflation?"])
document_vectors = model.encode_corpus([{"title": "Monetary policy", "text": "Central banks manage inflation."}])
```

The adapter computes and retains P1 and P2 only. The native packed representation is 2,048 bits (256 bytes) per text. For compatibility with MTEB's dense-vector interface, it returns 2,048 float32 coordinates whose cosine similarities preserve the P1/P2 weighted geometry.

The adapter pins the model artifact by revision and SHA-256. You can pass `artifact_path` to load the same artifact from a local file. `batch_size` controls inference batches; MTEB may supply a batch size per call.

## License

The inference source is licensed under PolyForm Noncommercial License 1.0.0. Model artifacts have their own license, CC BY-NC-ND 4.0, and are not included in this package. Review both licenses before use.

