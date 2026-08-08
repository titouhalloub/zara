"""
Minimal local text embeddings for the RAG query-resolution module.

In a production system this would be a real embedding model (e.g.
OpenAI text-embedding-3-small, as Zara's own published architecture
uses, paired with a vector store like ChromaDB). Pulling in an
embeddings API and a vector DB for a scoped demo would add a lot of
infrastructure for very little additional signal, so this module
implements the same *shape* of the pipeline -- vectorize, compare via
cosine similarity, gate on a confidence threshold -- using a small
deterministic TF-IDF implementation with no external dependencies.
Swapping this module out for a real embedding client would not
require touching any of its callers, since they only depend on
`embed()` and `cosine_similarity()`.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9']{1,}")

# A small stopword list matters more than usual here: the FAQ corpus is
# tiny, so without filtering, shared function words ("what", "is",
# "the"...) can dominate the similarity score between two otherwise
# unrelated questions and produce false-positive high-confidence matches.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "my", "your", "his",
    "her", "its", "our", "their", "and", "or", "but", "if", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "to", "from", "in", "out", "on", "off", "over", "under", "again",
    "do", "does", "did", "doing", "will", "would", "should", "can",
    "could", "may", "might", "must", "shall", "have", "has", "had",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in (m.lower() for m in _TOKEN_RE.findall(text)) if t not in _STOPWORDS]


class TfidfIndex:
    """A tiny TF-IDF index built once over a fixed corpus (the FAQ
    questions), then used to vectorize both that corpus and future
    queries against the same vocabulary/IDF weights."""

    def __init__(self, corpus: list[str]):
        self._corpus_tokens = [_tokenize(doc) for doc in corpus]
        self._idf = self._compute_idf(self._corpus_tokens)

    @staticmethod
    def _compute_idf(tokenized_docs: list[list[str]]) -> dict[str, float]:
        n_docs = len(tokenized_docs) or 1
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):
                doc_freq[term] += 1
        # Smoothed IDF so unseen terms don't blow up / divide by zero.
        return {term: math.log((1 + n_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()}

    def embed(self, text: str) -> dict[str, float]:
        tokens = _tokenize(text)
        if not tokens:
            return {}
        tf = Counter(tokens)
        max_tf = max(tf.values())
        return {
            term: (count / max_tf) * self._idf.get(term, 1.0)  # unseen terms get base IDF weight
            for term, count in tf.items()
        }

    def embed_corpus(self) -> list[dict[str, float]]:
        return [self.embed(" ".join(tokens)) for tokens in self._corpus_tokens]


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    shared = set(a) & set(b)
    numerator = sum(a[t] * b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return numerator / (norm_a * norm_b)
