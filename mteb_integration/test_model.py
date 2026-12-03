"""Fast tests for the MTEB adapter contract.

These tests do not download weights or datasets. Full artifact validation is
performed by ``verify_profile.py`` in the same directory.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import hashlib

import numpy as np

import model as model_module
from model import (
    ACTIVE_DIM,
    ACTIVE_WEIGHTS,
    MPHDCEEncoder,
    flatten_mteb_inputs,
    resolve_public_artifact,
    role_for_prompt,
)


class AdapterContractTests(unittest.TestCase):
    def test_active_dimension(self) -> None:
        self.assertEqual(ACTIVE_DIM, 3072)

    def test_prompt_roles(self) -> None:
        self.assertEqual(role_for_prompt("query"), "query")
        self.assertEqual(role_for_prompt("passage"), "document")
        self.assertEqual(role_for_prompt(None), "document")

    def test_flatten_current_batches(self) -> None:
        self.assertEqual(
            flatten_mteb_inputs([{"text": ["a", "b"]}, {"text": ["c"]}]),
            ["a", "b", "c"],
        )

    def test_flatten_direct_texts(self) -> None:
        self.assertEqual(flatten_mteb_inputs(["a", "b"]), ["a", "b"])

    def test_large_dataloader_streams_to_memmap_without_changing_vectors(self) -> None:
        class FakeEncoder:
            cfg = types.SimpleNamespace(cells=1024)
            weights = ACTIVE_WEIGHTS
            passage_len = 192

            @classmethod
            def load(cls, _path, *, weights):
                if weights != ACTIVE_WEIGHTS:
                    raise AssertionError("unexpected weights")
                return cls()

            def encode(self, texts, *, role, batch_size, weights):
                self.last_options = (role, batch_size, weights)
                return np.stack(
                    [np.full(ACTIVE_DIM, sum(map(ord, text)), dtype=np.float32) for text in texts]
                )

        class FakeDataset:
            def __len__(self):
                return 3

        class FakeLoader:
            dataset = FakeDataset()

            def __iter__(self):
                yield {"text": ["one", "two"]}
                yield {"text": ["three"]}

        fake_module = types.SimpleNamespace(HDCEncoder=FakeEncoder)
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            sys.modules, {"mp_hdc_inference": fake_module}
        ):
            options = {"model_path": "unused.npz", "batch_size": 2}
            eager = MPHDCEEncoder("local", "revision", **options)
            expected = eager.encode(["one", "two", "three"], prompt_type="query")
            streamed = MPHDCEEncoder(
                "local",
                "revision",
                **options,
                memmap_dir=temporary,
                memmap_threshold=2,
            )
            actual = streamed.encode(FakeLoader(), prompt_type="query")
            try:
                self.assertIsInstance(actual, np.memmap)
                self.assertEqual(actual.shape, (3, ACTIVE_DIM))
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, expected)
            finally:
                actual._mmap.close()

    def test_public_artifact_download_is_revision_pinned_and_hash_checked(self) -> None:
        payload = b"fixture artifact bytes"
        expected_hash = hashlib.sha256(payload).hexdigest()
        revision = "a" * 40
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(model_module, "ARTIFACT_SHA256", expected_hash),
            patch.object(model_module, "urlopen", return_value=BytesIO(payload)) as open_url,
        ):
            artifact = resolve_public_artifact(
                "DanielStrandt/MP-HDC", revision, cache_dir=temporary
            )
            self.assertEqual(artifact.read_bytes(), payload)
            self.assertEqual(artifact.parent.name, revision)
            resolve_public_artifact("DanielStrandt/MP-HDC", revision, cache_dir=temporary)
            open_url.assert_called_once()

    def test_public_artifact_rejects_mutable_revision(self) -> None:
        with self.assertRaisesRegex(ValueError, "full immutable"):
            resolve_public_artifact("DanielStrandt/MP-HDC", "main", cache_dir=".")


if __name__ == "__main__":
    unittest.main()

