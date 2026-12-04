"""Pinned P1/P2-only inference adapter for MTEB."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

MODEL_NAME = "nilmeruo/MP-HDC"
MODEL_REVISION = "5604c71bf79e6ba5eee951bb0b3f9f1c3e593356"
ARTIFACT_URL = (
    "https://huggingface.co/nilmeruo/MP-HDC/resolve/"
    f"{MODEL_REVISION}/mp_hdc_v45.npz"
)
ARTIFACT_SHA256 = "0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f"
ACTIVE_WEIGHTS = (1, 2, 0, 0, 0)
CELLS = 1024
EMBED_DIM = CELLS * 2
NATIVE_CODE_BITS = 2 * CELLS
NATIVE_CODE_BYTES = NATIVE_CODE_BITS // 8
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_artifact(path: str | Path | None, cache_dir: Path) -> Path:
    if path is not None:
        target = Path(path)
    else:
        target = cache_dir / f"mp_hdc_v45_{MODEL_REVISION}.npz"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".download")
            urllib.request.urlretrieve(ARTIFACT_URL, temporary)
            temporary.replace(target)
    if not target.is_file():
        raise FileNotFoundError(target)
    digest = _sha256(target)
    if digest != ARTIFACT_SHA256:
        raise RuntimeError(f"Artifact SHA-256 mismatch: {digest}")
    return target


def _text_items(batch: Any) -> list[str]:
    if isinstance(batch, str):
        return [batch]
    if isinstance(batch, Mapping):
        texts = batch.get("text")
        titles = batch.get("title")
        if isinstance(texts, str):
            title = titles if isinstance(titles, str) else ""
            return [(title + " " + texts).strip()]
        if isinstance(texts, (list, tuple)):
            if titles is None:
                titles = [""] * len(texts)
            elif isinstance(titles, str):
                titles = [titles] * len(texts)
            if not isinstance(titles, (list, tuple)) or len(titles) != len(texts):
                raise ValueError("MTEB title/text batch lengths do not match")
            out = []
            for title, text in zip(titles, texts, strict=True):
                if not isinstance(title, str) or not isinstance(text, str):
                    raise TypeError("MTEB title and text values must be strings")
                out.append((title + " " + text).strip())
            return out
        raise TypeError("Expected an MTEB mapping with a text field")
    if isinstance(batch, (list, tuple)):
        out = []
        for item in batch:
            out.extend(_text_items(item))
        return out
    raise TypeError(f"Unsupported MTEB batch type: {type(batch).__name__}")


class P1P2Encoder:
    """MTEB encoder that never computes, exports, or scores P3/P4/P5."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        revision: str | None = MODEL_REVISION,
        *,
        artifact_path: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 512,
        memmap_dir: str | Path = "/content/mp_hdc_mteb_vectors",
        memmap_threshold: int = 100_000,
    ) -> None:
        import torch
        from mp_hdc_inference import HDCEncoder

        if model_name != MODEL_NAME or revision != MODEL_REVISION:
            raise ValueError("Only the pinned MP-HDC artifact revision is supported")
        if batch_size < 1 or memmap_threshold < 1:
            raise ValueError("batch_size and memmap_threshold must be positive")
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but this runtime has no CUDA device")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            # Keep sign decisions stable relative to the validated FP32 runtime.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.batch_size = int(batch_size)
        self.memmap_dir = Path(memmap_dir)
        self.memmap_threshold = int(memmap_threshold)
        cache = Path(os.environ.get("MP_HDC_CACHE_DIR", Path.home() / ".cache" / "mp-hdc"))
        artifact_path = _resolve_artifact(artifact_path, cache)
        self.encoder = HDCEncoder.load(str(artifact_path), weights=ACTIVE_WEIGHTS)
        self.native = self.encoder.native
        if self.encoder.weights != ACTIVE_WEIGHTS or self.native.cfg.cells != CELLS:
            raise RuntimeError("Artifact does not match the frozen P1/P2 profile")
        # HDCEncoder.load verifies the artifact fingerprint first. Drop the
        # inactive three-plane head weights immediately; only the P1 slice and
        # the separate lexical P2 head remain reachable to this evaluator.
        active_hw = np.array(self.native.hw[:, :CELLS], copy=True, order="C")
        active_hb = np.array(self.native.hb[:CELLS], copy=True, order="C")
        active_hw.flags.writeable = False
        active_hb.flags.writeable = False
        self.native.hw = active_hw
        self.native.hb = active_hb
        self.native._arrays["hw"] = active_hw
        self.native._arrays["hb"] = active_hb
        self._memmap_paths: list[Path] = []
        self._gpu = None
        if self.device.type == "cuda":
            self._init_gpu()

    def _init_gpu(self) -> None:
        torch = self.torch
        n = self.native
        # The full five-plane head is deliberately not copied to the device.
        self._gpu = {
            "lex": torch.tensor(np.asarray(n.lex_table), device=self.device),
            "ctx": torch.tensor(np.asarray(n.ctx_table), device=self.device),
            "roles": torch.tensor(n.roles, device=self.device, dtype=torch.int32),
            "lw": torch.tensor(n.lw, device=self.device),
            "lb": torch.tensor(n.lb, device=self.device),
            "hw_p1": torch.tensor(n.hw, device=self.device),
            "hb_p1": torch.tensor(n.hb, device=self.device),
            "compress": (
                torch.tensor(n.compress, device=self.device)
                if n.compress is not None
                else None
            ),
            "rot1": torch.tensor(n.rot1, device=self.device, dtype=torch.long),
            "rot17": torch.tensor(n.rot17, device=self.device, dtype=torch.long),
        }

    def _encode_cpu(self, texts: list[str], role: str) -> np.ndarray:
        n = self.native
        length = self.encoder._length(role)
        rows = self.encoder._rows(texts, length)
        features = [n.features(row) for row in rows]
        lex = np.stack([x[0] for x in features]).astype(np.float32, copy=False)
        z = np.stack([x[1] for x in features]).astype(np.float32, copy=False)
        lex = n.norm(lex, n.cfg.width) @ n.lw + n.lb
        if n.compress is not None:
            z = z @ n.compress
        z = n.norm(z, n.cfg.bottleneck)
        # Only the first 1,024 output columns (P1) are evaluated.
        p1_logits = z @ n.hw[:, :CELLS] + n.hb[:CELLS]
        # P2 is the separate lexical head. The remaining three planes are
        # neither projected nor materialized.
        p2_logits = lex
        return self._dense_active(p1_logits >= 0, p2_logits >= 0)

    def _encode_gpu(self, texts: list[str], role: str) -> np.ndarray:
        torch = self.torch
        g = self._gpu
        n = self.native
        rows = self.encoder._rows(texts, self.encoder._length(role))
        max_len = max(1, max(map(len, rows), default=1))
        ids_np = np.full((len(rows), max_len), n.cfg.pad_id, dtype=np.int64)
        for i, row in enumerate(rows):
            ids_np[i, : len(row)] = row
        ids = torch.as_tensor(ids_np, device=self.device, dtype=torch.long)
        batch, seq_len = ids.shape
        with torch.inference_mode():
            x = g["ctx"][ids].to(torch.int32)
            lex = g["lex"][ids].to(torch.int32).sum(dim=1).to(torch.float32)
            valid = (ids != n.cfg.pad_id) & (ids != n.cfg.unk_id)
            count = valid.sum(dim=1).clamp_min(1).to(torch.float32).unsqueeze(1)

            # These are the shared input features used by the native encoder.
            a = x.sum(dim=1, dtype=torch.int32).to(torch.float32) / (64.0 * count)
            pos = torch.arange(seq_len, device=self.device) % 8
            role_vectors = g["roles"][pos].unsqueeze(0)
            b = (x * role_vectors).sum(dim=1, dtype=torch.int32).to(torch.float32) / (64.0 * count)
            if seq_len > 1:
                old = x[:, :-1, :].index_select(2, g["rot1"])
                c = (x[:, 1:, :] * old).sum(dim=1, dtype=torch.int32).to(torch.float32)
            else:
                c = torch.zeros((batch, n.cfg.context_width or n.cfg.width), device=self.device, dtype=torch.float32)
            c = c / (1024.0 * count)
            if seq_len > 2:
                old = x[:, :-2, :].index_select(2, g["rot17"])
                d = (x[:, 2:, :] * old).sum(dim=1, dtype=torch.int32).to(torch.float32)
            else:
                d = torch.zeros((batch, n.cfg.context_width or n.cfg.width), device=self.device, dtype=torch.float32)
            d = d / (1024.0 * count)
            z = torch.cat((a, b, c, d), dim=1)
            if g["compress"] is not None:
                z = z @ g["compress"]
            z_norm = z * (n.cfg.bottleneck**0.5) / torch.linalg.vector_norm(
                z, dim=1, keepdim=True
            ).clamp_min(1e-8)
            lex_norm = lex * (n.cfg.width**0.5) / torch.linalg.vector_norm(
                lex, dim=1, keepdim=True
            ).clamp_min(1e-8)
            p1_logits = z_norm @ g["hw_p1"] + g["hb_p1"]
            p2_logits = lex_norm @ g["lw"] + g["lb"]
            p1 = (p1_logits >= 0).cpu().numpy()
            p2 = (p2_logits >= 0).cpu().numpy()
        return self._dense_active(p1, p2)

    @staticmethod
    def _dense_active(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        # [P1, sqrt(2)*P2] / sqrt(3*1024) preserves the weighted
        # Hamming/cosine geometry of [P1, P2, P2] without duplicate coordinates.
        # Float32 reduction order can make final similarities differ by ~1e-6.
        scale1 = np.float32(1.0 / np.sqrt(3.0 * CELLS))
        scale2 = np.float32(np.sqrt(2.0 / (3.0 * CELLS)))
        out = np.empty((len(p1), EMBED_DIM), dtype=np.float32)
        out[:, :CELLS] = np.where(p1, scale1, -scale1)
        out[:, CELLS:] = np.where(p2, scale2, -scale2)
        return out

    def _encode_batch(self, texts: list[str], role: str) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors = (
                self._encode_gpu(batch, role)
                if self.device.type == "cuda"
                else self._encode_cpu(batch, role)
            )
            chunks.append(vectors)
        if not chunks:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def encode(
        self,
        inputs: Any,
        *,
        prompt_type: Any = None,
        task_metadata: Any = None,
        hf_split: str | None = None,
        hf_subset: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        del task_metadata, hf_split, hf_subset
        batch_size = int(kwargs.get("batch_size", self.batch_size))
        prior = self.batch_size
        self.batch_size = batch_size
        role_value = getattr(prompt_type, "value", prompt_type)
        role = "query" if str(role_value).lower() in {"query", "question"} else "document"
        try:
            dataset = getattr(inputs, "dataset", None)
            if dataset is None or not hasattr(inputs, "__iter__"):
                texts = _text_items(inputs)
                return self._encode_batch(texts, role)

            expected = len(dataset)
            if expected < self.memmap_threshold:
                batches = [self._encode_batch(_text_items(b), role) for b in inputs]
                return (
                    np.concatenate(batches, axis=0)
                    if batches
                    else np.empty((0, EMBED_DIM), np.float32)
                )

            self.memmap_dir.mkdir(parents=True, exist_ok=True)
            path = self.memmap_dir / f"{time.time_ns()}_{expected}_{role}.f32"
            out = np.memmap(path, mode="w+", dtype=np.float32, shape=(expected, EMBED_DIM))
            self._memmap_paths.append(path)
            offset = 0
            for batch in inputs:
                vectors = self._encode_batch(_text_items(batch), role)
                end = offset + len(vectors)
                if end > expected:
                    raise RuntimeError("MTEB yielded more rows than the dataset length")
                out[offset:end] = vectors
                offset = end
            if offset != expected:
                raise RuntimeError(f"MTEB yielded {offset} rows; expected {expected}")
            out.flush()
            return out
        finally:
            self.batch_size = prior

    def encode_queries(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="query", **kwargs)

    def encode_corpus(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="document", **kwargs)

    @staticmethod
    def similarity(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        return np.asarray(embeddings1) @ np.asarray(embeddings2).T

    @staticmethod
    def similarity_pairwise(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        a = np.asarray(embeddings1)
        b = np.asarray(embeddings2)
        if a.shape != b.shape:
            raise ValueError("pairwise similarity requires matching shapes")
        return np.sum(a * b, axis=-1)

    def release_task_memory(self) -> None:
        for path in self._memmap_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._memmap_paths.clear()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()



