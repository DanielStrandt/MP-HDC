"""MTEB integration for the released MP-HDC CPU runtime.

The adapter deliberately depends on the public ``mp_hdc_inference`` package
instead of copying model or tokenizer logic into the MTEB layer.
"""

from .model import MPHDCEEncoder, flatten_mteb_inputs, role_for_prompt

__all__ = ["MPHDCEEncoder", "flatten_mteb_inputs", "role_for_prompt"]

