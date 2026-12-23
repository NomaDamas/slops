import math
import re
from collections import Counter
from typing import Dict, List


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize_bm25(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: List[str] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 1.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[tuple]] = {}

    def index(self, corpus: Dict[str, str]) -> None:
        self.doc_ids = list(corpus.keys())
        n_docs = len(self.doc_ids)
        self.doc_lens = []
        df: Counter = Counter()
        self.postings = {}

        for doc_idx, did in enumerate(self.doc_ids):
            tokens = tokenize_bm25(corpus[did])
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            for tok, freq in tf.items():
                df[tok] += 1
                self.postings.setdefault(tok, []).append((doc_idx, freq))

        self.avgdl = (sum(self.doc_lens) / max(n_docs, 1)) if n_docs > 0 else 1.0
        self.idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def retrieve(self, queries: Dict[str, str], top_k: int = 100) -> Dict[str, List[str]]:
        rankings: Dict[str, List[str]] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        for qid, qtext in queries.items():
            q_tokens = tokenize_bm25(qtext)
            scores: Dict[int, float] = {}
            for tok in q_tokens:
                idf = self.idf.get(tok)
                if idf is None:
                    continue
                for doc_idx, tf in self.postings[tok]:
                    dl = self.doc_lens[doc_idx]
                    denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                    scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0) / denom)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            rankings[qid] = [self.doc_ids[idx] for idx, _ in ranked]
        return rankings
