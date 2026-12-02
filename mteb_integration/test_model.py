"""Fast tests for the MTEB adapter contract.

These tests do not download weights or datasets. Full artifact validation is
performed by ``verify_profile.py`` in the same directory.
"""

from __future__ import annotations

import unittest

from model import ACTIVE_DIM, flatten_mteb_inputs, role_for_prompt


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


if __name__ == "__main__":
    unittest.main()

