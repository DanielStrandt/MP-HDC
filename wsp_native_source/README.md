# MP-HDC inference runtime

`mp-hdc-inference` provides CPU inference for the public MP-HDC native artifact. It has no MTEB dependency or MTEB adapter. The MTEB wrapper lives in the MTEB repository; model weights are downloaded separately.

## Install

```bash
pip install mp-hdc-inference==0.3.0
```

The runtime requires NumPy, `tokenizers`, and `threadpoolctl`. It accepts the converted `.npz` artifact format only. Private or training `.pt` checkpoints are not supported by the inference wheel.

## Encode text

```python
from mp_hdc_inference import HDCEncoder

encoder = HDCEncoder.load("mp_hdc_v45.npz", weights=(1, 2, 0, 0, 0))
query_codes = encoder.encode_packed(["How do interest rates affect inflation?"], role="query")
document_vectors = encoder.encode(["Central banks adjust interest rates."], role="document")
```

The packed codes contain five planes. The selected P1/P2 profile has a 2,048-bit native representation (256 bytes per text). Dense vectors repeat active planes according to the selected weights so cosine similarity matches the weighted binary score. The MTEB wrapper may use a cosine-equivalent compact dense view while keeping the registered embedding dimension consistent with its output.

## License

The inference source is licensed under PolyForm Noncommercial License 1.0.0. Model artifacts have their own license, CC BY-NC-ND 4.0, and are not included in this package.

