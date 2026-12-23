import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict

from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[\u3400-\u9fff]+|(?:(?![\u3400-\u9fff])[^\W_])+", re.UNICODE)


def tokenize(text):
    tokens = []
    for match in TOKEN.finditer(unicodedata.normalize("NFKC", text).casefold()):
        value = match.group()
        if "\u3400" <= value[0] <= "\u9fff":
            tokens.extend(value)
            tokens.extend(a + b for a, b in itertools.pairwise(value))
        else:
            tokens.append(value)
    return tokens


class BM25Store:
    def __init__(self, payload):
        self.payload = payload

    @classmethod
    def build(cls, documents):
        corpus = [tokenize(document) for document in documents]
        postings = defaultdict(list)
        for doc, tokens in enumerate(corpus):
            for term, count in Counter(tokens).items():
                postings[term].append((doc, count))
        stats = BM25Okapi(corpus) if postings else None
        return cls(
            {
                "idf": stats.idf if stats else {},
                "postings": postings,
                "lengths": [len(tokens) for tokens in corpus],
                "avgdl": stats.avgdl if stats else 0,
                "k1": 1.5,
                "b": 0.75,
            }
        )

    def save(self, path):
        path.write_text(json.dumps(self.payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def search(self, query, limit):
        p = self.payload
        scores = defaultdict(float)
        for term, occurrences in Counter(tokenize(query)).items():
            if term not in p["postings"]:
                continue
            for doc, count in p["postings"][term]:
                normalizer = p["k1"] * (
                    1 - p["b"] + p["b"] * p["lengths"][doc] / p["avgdl"]
                )
                scores[doc] += (
                    occurrences
                    * p["idf"][term]
                    * (count * (p["k1"] + 1))
                    / (count + normalizer)
                )
        return sorted(scores, key=lambda doc: (-scores[doc], doc))[:limit]
