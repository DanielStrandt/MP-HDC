"""MP-HDC CPU inference. No training dependencies imported at package import."""
from .runtime import (HDCEncoder, NativeConfig, NativeWeights, DEFAULT_WEIGHTS,
                      weighted_float, weighted_packed, weighted_distance, cosine_from_distance)
from .index import BinaryIndex, SearchHit

__version__ = '0.3.0'
__all__ = ['HDCEncoder','NativeConfig','NativeWeights','BinaryIndex','SearchHit',
           'DEFAULT_WEIGHTS','weighted_float','weighted_packed','weighted_distance',
           'cosine_from_distance']

