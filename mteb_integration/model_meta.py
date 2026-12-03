"""Concrete candidate metadata for the MTEB model-registry change.

The model and paper references are immutable GitHub revisions. Training-data
provenance remains unknown until the original training records are audited;
``None`` avoids asserting that the model has no MTEB training overlap.
"""

from __future__ import annotations

from collections.abc import Iterable

from .model import MPHDCEEncoder

MODEL_NAME = "DanielStrandt/MP-HDC"
ARTIFACT_REVISION = "b9cee4a0d74f83a3c75e81887d6a2819d924db87"
PAPER_REVISION = "666738f9bc51c17c362f470348868c0cee291c22"
PAPER_URL = (
    "https://github.com/DanielStrandt/MP-HDC/blob/"
    f"{PAPER_REVISION}/FINAL/MP-HDC_V4.5_Technical_Report_Authored%20%282%29.pdf"
)
TRAINING_CODE_URL = (
    "https://github.com/DanielStrandt/MP-HDC/blob/"
    f"{PAPER_REVISION}/FINAL/mp_hdc_v45_relational.py"
)
CITATION = f"""@misc{{strandt2026mphdc,
  title = {{MP-HDC V4.5: Hyperdimensional Semantic Embeddings}},
  author = {{Strandt, Daniel}},
  year = {{2026}},
  url = {{{PAPER_URL}}}
}}"""


def build_model_meta(*, training_datasets: Iterable[str] | None = None):
    """Build the candidate ``ModelMeta`` using the published immutable artifact."""
    from mteb.models import ModelMeta
    from mteb.types import OutputDType

    return ModelMeta(
        name=MODEL_NAME,
        loader=MPHDCEEncoder,
        languages=["eng-Latn"],
        open_weights=True,
        revision=ARTIFACT_REVISION,
        release_date="2026-12-02",
        n_parameters=15_023_616,
        memory_usage_mb=60,
        embed_dim=3072,
        license="cc-by-nc-nd-4.0",
        max_tokens=192,
        reference=PAPER_URL,
        similarity_fn_name="cosine",
        framework=["NumPy"],
        use_instructions=False,
        public_training_code=TRAINING_CODE_URL,
        public_training_data=None,
        # None is unknown provenance; an empty set would assert no overlap.
        training_datasets=(
            None if training_datasets is None else set(training_datasets)
        ),
        citation=CITATION,
        output_dtypes=[OutputDType.FLOAT32],
        extra_requirements_groups=["mp-hdc"],
    )
