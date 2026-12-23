import importlib.util
import unittest

if not all(
    importlib.util.find_spec(x) for x in ("faiss", "rank_bm25", "numpy", "PIL", "av")
):
    raise unittest.SkipTest("Install the media and hybrid extras")

import numpy as np

from longscope.hybrid import HybridIndex, reciprocal_rank_fusion


class HybridTests(unittest.TestCase):
    def test_dense_and_sparse(self):
        features = np.eye(5, 2048, dtype=np.float32)
        index = HybridIndex(features, ["bus", "bike", "雪山", "road", "train"])
        result = index.search("雪山", features[2], 5)
        self.assertEqual([result[k][0] for k in ("hnsw", "bm25", "rrf")], [2, 2, 2])

    def test_rank_fusion(self):
        self.assertEqual(reciprocal_rank_fusion([[2, 1], [3, 1]]), [1, 2, 3])
