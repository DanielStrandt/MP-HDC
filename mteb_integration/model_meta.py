"""Template for the MP-HDC entry proposed to the MTEB model registry.

Copy this function into the MTEB repository only after the model artifact has
an immutable public revision and the license has been confirmed with MTEB
maintainers. The required values are arguments on purpose: do not submit
placeholders or a mutable branch name.
"""

from __future__ import annotations

from typing import Iterable

from .model import MPHDCEEncoder


def build_model_meta(
    *,
    name: str,
    revision: str,
    reference: str,
    memory_usage_mb: int,
    training_datasets: Iterable[str] | None = None,
):
    """Build the final ``ModelMeta`` object inside an MTEB checkout."""
    from mteb.models import ModelMeta
    from mteb.types import OutputDType

    return ModelMeta(
        name=name,
        loader=MPHDCEEncoder,
        languages=["eng-Latn"],
        open_weights=True,
        revision=revision,
        release_date="2026-12-02",
        n_parameters=15_023_616,
        memory_usage_mb=memory_usage_mb,
        embed_dim=3072,
        license="cc-by-nc-nd-4.0",
        max_tokens=192,
        reference=reference,
        similarity_fn_name="cosine",
        framework=["NumPy"],
        use_instructions=False,
        public_training_code="https://github.com/DanielStrandt/MP-HDC",
        # The repository contains training code, not a frozen public copy of
        # every source dataset. Keep this unset until an auditable data release
        # is available; do not point this field at the code repository.
        public_training_data=None,
        # None means provenance is not audited; an empty set asserts no overlap.
        training_datasets=(
            None if training_datasets is None else set(training_datasets)
        ),
        output_dtypes=[OutputDType.FLOAT32],
    )
