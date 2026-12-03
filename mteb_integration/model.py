"""MTEB encoder adapter for the frozen MP-HDC V4.5 active profile.

The official MTEB representation is the cosine-equivalent dense form of the
deployed weighted binary score:

    D = H(P1) + 2 * H(P2)

The runtime repeats P2 twice and returns [P1, P2, P2] as signed float32
dimensions. Cosine similarity is therefore monotonic with the deployed score.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any
from urllib.request import Request, urlopen

import numpy as np

ACTIVE_WEIGHTS = (1, 2, 0, 0, 0)
ACTIVE_CELLS = 1024
ACTIVE_DIM = ACTIVE_CELLS * sum(ACTIVE_WEIGHTS)
MODEL_MAX_TOKENS = 192
ARTIFACT_RELATIVE_PATH = "model_eval/mp_hdc_v45.npz"
ARTIFACT_SHA256 = "0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f"


def resolve_public_artifact(
    model_name: str,
    revision: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Fetch the frozen artifact from its immutable public GitHub revision."""
    owner_repo = model_name.strip("/").split("/")
    if len(owner_repo) != 2 or not all(owner_repo):
        raise ValueError("model_name must be the public GitHub owner/repository")
    if len(revision) != 40 or any(char not in "0123456789abcdefABCDEF" for char in revision):
        raise ValueError("revision must be a full immutable 40-character commit SHA")

    cache_root = Path(
        cache_dir
        or os.environ.get("MP_HDC_CACHE_DIR")
        or (Path.home() / ".cache" / "mp-hdc")
    )
    artifact_path = cache_root / owner_repo[0] / owner_repo[1] / revision / "mp_hdc_v45.npz"

    def matches_checksum(path: Path) -> bool:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest() == ARTIFACT_SHA256

    if artifact_path.is_file() and matches_checksum(artifact_path):
        return artifact_path

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://raw.githubusercontent.com/{owner_repo[0]}/{owner_repo[1]}/"
        f"{revision}/{ARTIFACT_RELATIVE_PATH}"
    )
    fd, temporary_name = tempfile.mkstemp(
        prefix="mp_hdc_v45_", suffix=".npz", dir=artifact_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as target:
            request = Request(url, headers={"User-Agent": "mp-hdc-mteb-adapter"})
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, target)
        if not matches_checksum(temporary_path):
            raise ValueError(
                "Downloaded MP-HDC artifact does not match the pinned SHA-256"
            )
        os.replace(temporary_path, artifact_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return artifact_path


def role_for_prompt(prompt_type: Any) -> str:
    """Map MTEB prompt types to the checkpoint's query/document token budgets."""
    value = getattr(prompt_type, "value", prompt_type)
    value = str(value).lower() if value is not None else ""
    return "query" if value in {"query", "question"} else "document"


def _text_items(value: Any) -> list[Any]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        if "text" in value and isinstance(value["text"], str):
            item = {"text": value["text"]}
            if isinstance(value.get("title"), str):
                item["title"] = value["title"]
            return [item]
        if "text" in value and isinstance(value["text"], (list, tuple)):
            if not all(isinstance(text, str) for text in value["text"]):
                raise TypeError("MTEB batch text values must be strings")
            return list(value["text"])
        raise TypeError("MTEB input mappings must contain a string 'text' field")
    if isinstance(value, (list, tuple)):
        return list(value)
    raise TypeError(f"Unsupported MTEB input batch: {type(value).__name__}")


def flatten_mteb_inputs(inputs: Any) -> list[Any]:
    """Accept both current batched MTEB input and simple list-style calls.

    Current MTEB custom encoders receive an iterable of batches, usually
    mappings with a ``text`` field. Supporting direct strings/lists also makes
    the adapter easy to smoke-test outside MTEB.
    """
    if isinstance(inputs, (str, Mapping)):
        return _text_items(inputs)
    if isinstance(inputs, (list, tuple)):
        if all(isinstance(x, str) for x in inputs):
            return list(inputs)
        result: list[Any] = []
        for batch in inputs:
            result.extend(_text_items(batch))
        return result
    if isinstance(inputs, Iterable):
        result = []
        for batch in inputs:
            result.extend(_text_items(batch))
        return result
    raise TypeError(f"Unsupported MTEB input: {type(inputs).__name__}")


class MPHDCEEncoder:
    """Custom MTEB encoder backed by ``mp_hdc_inference.HDCEncoder``.

    ``model_name`` is normally a local artifact path during development and a
    Hugging Face repository ID in the official MTEB model implementation. The
    official implementation should resolve the immutable model revision to a
    local ``.npz`` artifact before constructing this class.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        *,
        model_path: str | None = None,
        weights: tuple[int, int, int, int, int] = ACTIVE_WEIGHTS,
        batch_size: int = 128,
        memmap_dir: str | None = None,
        memmap_threshold: int = 100_000,
        device: str = "cpu",
        **_: Any,
    ) -> None:
        if device not in {"cpu", "None", "none"}:
            raise ValueError("MP-HDC MTEB evaluation is CPU-only; use device='cpu'")
        if tuple(weights) != ACTIVE_WEIGHTS:
            raise ValueError(
                f"MTEB submission is frozen to weights={ACTIVE_WEIGHTS}; "
                "do not tune the profile on test results"
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        from mp_hdc_inference import HDCEncoder

        artifact = (
            Path(model_path)
            if model_path is not None
            else resolve_public_artifact(model_name, revision)
        )
        self.model_name = model_name
        self.revision = revision
        self.batch_size = int(batch_size)
        if memmap_threshold < 1:
            raise ValueError("memmap_threshold must be positive")
        self.memmap_threshold = int(memmap_threshold)
        self.memmap_dir = Path(memmap_dir) if memmap_dir else None
        self._memmap_paths: list[Path] = []
        self.encoder = HDCEncoder.load(artifact, weights=ACTIVE_WEIGHTS)
        # MTEB's direct ``mock_run`` API expects a loaded encoder to expose
        # these two metadata fields. The official registry loader will attach
        # the complete ModelMeta object when it constructs the model.
        self.mteb_model_meta = SimpleNamespace(
            name=model_name,
            revision=revision,
            modalities=["text"],
        )

        if self.encoder.cfg.cells != ACTIVE_CELLS:
            raise ValueError("Expected the released 1,024-cell MP-HDC configuration")
        if self.encoder.weights != ACTIVE_WEIGHTS:
            raise ValueError("Loaded artifact does not use the frozen active profile")
        if self.encoder.passage_len != MODEL_MAX_TOKENS:
            raise ValueError(
                f"Expected passage_len={MODEL_MAX_TOKENS}, "
                f"got {self.encoder.passage_len}"
            )

    def encode(
        self,
        inputs: Any,
        *,
        task_metadata: Any = None,
        hf_split: str | None = None,
        hf_subset: str | None = None,
        prompt_type: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        del task_metadata, hf_split, hf_subset
        role = role_for_prompt(prompt_type)
        batch_size = int(kwargs.get("batch_size", self.batch_size))

        # MTEB retrieval tasks can pass millions of examples in one DataLoader.
        # Keep those batches streaming and write vectors to a file-backed array;
        # returning an ndarray-compatible memmap preserves values and dtype.
        dataset = getattr(inputs, "dataset", None)
        if dataset is None or not hasattr(inputs, "__iter__"):
            texts = flatten_mteb_inputs(inputs)
            result = self.encoder.encode(
                texts, role=role, batch_size=batch_size, weights=ACTIVE_WEIGHTS
            )
            result = np.asarray(result, dtype=np.float32)
        else:
            expected_rows = len(dataset)
            if expected_rows < self.memmap_threshold:
                texts = flatten_mteb_inputs(inputs)
                result = self.encoder.encode(
                    texts, role=role, batch_size=batch_size, weights=ACTIVE_WEIGHTS
                )
                result = np.asarray(result, dtype=np.float32)
            else:
                directory = self.memmap_dir
                if directory is None:
                    directory = Path(tempfile.gettempdir()) / "mp_hdc_mteb"
                directory.mkdir(parents=True, exist_ok=True)
                fd, raw_path = tempfile.mkstemp(prefix="embeddings_", suffix=".f32", dir=directory)
                import os

                os.close(fd)
                path = Path(raw_path)
                self._memmap_paths.append(path)
                result = np.memmap(path, mode="w+", dtype=np.float32, shape=(expected_rows, ACTIVE_DIM))
                offset = 0
                for batch in inputs:
                    texts = _text_items(batch)
                    if not texts:
                        continue
                    vectors = self.encoder.encode(
                        texts,
                        role=role,
                        batch_size=batch_size,
                        weights=ACTIVE_WEIGHTS,
                    )
                    vectors = np.asarray(vectors, dtype=np.float32)
                    end = offset + len(vectors)
                    if end > expected_rows:
                        raise RuntimeError("MTEB DataLoader yielded more rows than its dataset length")
                    result[offset:end] = vectors
                    offset = end
                if offset != expected_rows:
                    raise RuntimeError(f"MTEB DataLoader yielded {offset} rows; expected {expected_rows}")
                result.flush()
        if result.ndim != 2 or result.shape[1] != ACTIVE_DIM:
            raise RuntimeError(
                f"Expected shape (n, {ACTIVE_DIM}), got {result.shape}"
            )
        if not np.isfinite(result).all():
            raise RuntimeError("MP-HDC produced non-finite embeddings")
        if isinstance(result, np.memmap):
            return result
        return np.ascontiguousarray(result)

    def encode_queries(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="query", **kwargs)

    def encode_corpus(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="document", **kwargs)

    def similarity(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
    ) -> np.ndarray:
        """Cosine similarity for already unit-normalized adapter outputs."""
        return np.asarray(embeddings1) @ np.asarray(embeddings2).T

    def similarity_pairwise(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
    ) -> np.ndarray:
        """Pairwise cosine similarity for corresponding rows."""
        a = np.asarray(embeddings1)
        b = np.asarray(embeddings2)
        if a.shape != b.shape:
            raise ValueError("pairwise similarity requires matching shapes")
        return np.sum(a * b, axis=-1)

