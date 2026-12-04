"""MP-HDC CPU inference. No training dependencies imported at package import."""
from .runtime import (HDCEncoder, NativeConfig, NativeWeights, DEFAULT_WEIGHTS,
                      weighted_float, weighted_packed, weighted_distance, cosine_from_distance)
from .index import BinaryIndex, SearchHit
from .mteb_runtime import P1P2Encoder

__version__ = '0.2.0'
__all__ = ['HDCEncoder','NativeConfig','NativeWeights','BinaryIndex','SearchHit',
           'P1P2Encoder','DEFAULT_WEIGHTS','weighted_float','weighted_packed',
           'weighted_distance','cosine_from_distance']

