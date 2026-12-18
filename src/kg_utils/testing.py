"""kg_utils.testing -- helpers for KG test suites.

:class:`HashEmbedder` stands in for the sentence-transformer at the model
boundary, so a test can build and query a real store without downloading a
model. Stdlib only.

Typical use::

    from kg_utils.testing import HashEmbedder

    kg = MyKG(repo, embedder=HashEmbedder())
"""

from __future__ import annotations

import math
import re
import zlib

from kg_utils.embedder import Embedder

__all__ = ["HashEmbedder"]

_WORD_RE = re.compile(r"\w+")


class HashEmbedder(Embedder):
    """A model-free embedder: each word hashed into one of *dim* dimensions.

    Texts that share words score closer, which is enough to rank a small
    test corpus. The same text always gives the same unit vector, in every
    process; empty text gives a zero vector.

    :param dim: Embedding dimension. 384 matches the fleet's default model.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str], encode_batch_size: int = 64) -> list[list[float]]:
        """Embed each text as a normalized bag of hashed words.

        :param texts: Texts to embed.
        :param encode_batch_size: Ignored; kept for the ``Embedder`` signature.
        :return: One vector of length ``dim`` per text.
        """
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in _WORD_RE.findall(text.lower()):
            v[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]
