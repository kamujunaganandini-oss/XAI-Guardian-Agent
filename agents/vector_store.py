"""
Lightweight in-process vector store using numpy cosine similarity.
Drop-in replacement for FAISS — no external dependencies required.

Interface:
    store = VectorStore()
    store.add(text, metadata)
    results = store.search(query_text, k=3)
"""
import math
import re
from typing import Optional


class VectorStore:
    """
    TF-IDF style sparse vector store with cosine similarity retrieval.
    Works entirely in-process with zero external dependencies.
    Sufficient for RAG over a few hundred anomaly/hypothesis records per session.
    """

    def __init__(self):
        self._docs: list[dict] = []          # {"text", "metadata", "vec"}
        self._vocab: dict[str, int] = {}     # token → index
        self._idf: list[float] = []          # idf per token

    # ── PUBLIC API ────────────────────────────────────────────────────────

    def add(self, text: str, metadata: dict | None = None) -> int:
        """Add a document. Returns its integer id."""
        doc_id = len(self._docs)
        self._docs.append({"text": text, "metadata": metadata or {}, "vec": None})
        self._rebuild_index()
        return doc_id

    def add_many(self, items: list[tuple[str, dict]]):
        """Bulk add (text, metadata) pairs and rebuild index once."""
        for text, meta in items:
            self._docs.append({"text": text, "metadata": meta or {}, "vec": None})
        self._rebuild_index()

    def search(self, query: str, k: int = 3) -> list[dict]:
        """
        Return up to k most similar documents.
        Each result: {"text", "metadata", "score"}
        """
        if not self._docs or not self._vocab:
            return []
        q_vec = self._vectorise(query)
        scored = []
        for doc in self._docs:
            score = self._cosine(q_vec, doc["vec"])
            scored.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": round(score, 4),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def clear(self):
        self._docs.clear()
        self._vocab.clear()
        self._idf.clear()

    def __len__(self):
        return len(self._docs)

    # ── INTERNAL ──────────────────────────────────────────────────────────

    def _tokenise(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _rebuild_index(self):
        """Re-compute vocabulary, IDF, and all document vectors."""
        if not self._docs:
            return

        # Build vocab from all docs
        all_tokens: set[str] = set()
        doc_tokens = [self._tokenise(d["text"]) for d in self._docs]
        for toks in doc_tokens:
            all_tokens.update(toks)
        self._vocab = {t: i for i, t in enumerate(sorted(all_tokens))}

        V = len(self._vocab)
        N = len(self._docs)

        # IDF: log((N+1) / (df+1)) + 1
        df = [0.0] * V
        for toks in doc_tokens:
            for t in set(toks):
                if t in self._vocab:
                    df[self._vocab[t]] += 1
        self._idf = [math.log((N + 1) / (df[i] + 1)) + 1 for i in range(V)]

        # Re-vectorise all docs
        for doc, toks in zip(self._docs, doc_tokens):
            doc["vec"] = self._tfidf_vec(toks)

    def _vectorise(self, text: str) -> list[float]:
        return self._tfidf_vec(self._tokenise(text))

    def _tfidf_vec(self, tokens: list[str]) -> list[float]:
        V = len(self._vocab)
        vec = [0.0] * V
        tf: dict[str, int] = {}
        for t in tokens:
            if t in self._vocab:
                tf[t] = tf.get(t, 0) + 1
        n = len(tokens) or 1
        for t, count in tf.items():
            idx = self._vocab[t]
            vec[idx] = (count / n) * self._idf[idx]
        return vec

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)
