"""Validate one MP-HDC artifact against the official MTEB adapter contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model import ACTIVE_DIM, ACTIVE_WEIGHTS, MPHDCEEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Converted MP-HDC .npz artifact")
    parser.add_argument("--revision", default="local")
    args = parser.parse_args()

    adapter = MPHDCEEncoder(args.model, args.revision, model_path=args.model)
    texts = [
        "Central banks can raise interest rates to reduce inflation.",
        "Monetary policy can affect prices and borrowing costs.",
        "Positive reinforcement is useful for dog training.",
    ]
    queries = [{"text": texts[:2]}]
    docs = [{"text": texts}]
    q = adapter.encode_queries(queries)
    d = adapter.encode_corpus(docs)

    if q.shape != (2, ACTIVE_DIM) or d.shape != (3, ACTIVE_DIM):
        raise AssertionError(f"unexpected shapes: {q.shape}, {d.shape}")
    if q.dtype != np.float32 or d.dtype != np.float32:
        raise AssertionError("MTEB embeddings must be contiguous float32 arrays")
    if not np.isfinite(q).all() or not np.isfinite(d).all():
        raise AssertionError("non-finite embedding output")
    if not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5):
        raise AssertionError("query embeddings are not unit normalized")
    if not np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5):
        raise AssertionError("document embeddings are not unit normalized")

    print({
        "model": str(Path(args.model)),
        "revision": args.revision,
        "weights": ACTIVE_WEIGHTS,
        "query_shape": list(q.shape),
        "document_shape": list(d.shape),
        "embedding_dimension": ACTIVE_DIM,
        "status": "PASS",
    })


if __name__ == "__main__":
    main()

