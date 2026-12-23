"""Optional HNSW/BM25 comparison on an already pooled window matrix."""

import faiss
import numpy as np

from .bm25 import BM25Store
from .gallery import normalize


def reciprocal_rank_fusion(lists, limit=20, k=60):
    scores = {}
    for channel in lists:
        for rank, idx in enumerate(channel, 1):
            scores[idx] = scores.get(idx, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


class HybridIndex:
    def __init__(
        self, matrix, documents, *, dim=2048, m=32, construction=200, search=64
    ):
        if (
            len(matrix) != len(documents)
            or dim not in (512, 2048)
            or matrix.shape[1] < dim
        ):
            raise ValueError(
                "One transcript per indexed window and a valid prefix dimension required"
            )
        self.dim = dim
        self.sparse = BM25Store.build(documents)
        self.dense = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        self.dense.hnsw.efConstruction = construction
        self.dense.hnsw.efSearch = search
        self.dense.add(normalize(matrix[:, :dim]))

    def search(self, text, vector, limit=20):
        query = normalize(np.asarray(vector).reshape(1, -1)[:, : self.dim])
        _, ids = self.dense.search(query, limit)
        dense = [int(i) for i in ids[0] if i >= 0]
        sparse = self.sparse.search(text, limit)
        return {
            "hnsw": dense,
            "bm25": sparse,
            "rrf": reciprocal_rank_fusion([dense, sparse], limit),
        }
