"""
Small, dependency-free TF-IDF embedding function for Chroma.

Why not just use Chroma's DefaultEmbeddingFunction (ONNX MiniLM)? That model
is English-centric and, on this project's small German-language demo corpus,
produced noticeably worse rankings than a plain TF-IDF vector space (verified
empirically while building this project - see docs/architecture.md,
"Why TF-IDF instead of a neural embedder"). TF-IDF is also fully transparent
and reproducible: every retrieval can be explained in terms of concrete
shared terms, which matters for an editorial tool where journalists need to
trust *why* a source was surfaced.

Swap this for a proper multilingual sentence-transformer
(e.g. paraphrase-multilingual-MiniLM-L12-v2) once the corpus grows beyond a
small demo set and semantic (not just lexical) matching starts to matter.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List

from chromadb.utils.embedding_functions import EmbeddingFunction

TOKEN_RE = re.compile(r"[a-zäöüß]+", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class TfidfEmbeddingFunction(EmbeddingFunction):
    """Chroma-compatible embedding function backed by a fitted TF-IDF vocabulary."""

    def __init__(self, vocab_path: str):
        self._vocab_path = vocab_path
        self._vocab: Dict[str, int] = {}
        self._idf: List[float] = []
        if os.path.exists(vocab_path):
            self._load()

    # -- fitting -----------------------------------------------------------
    def fit(self, documents: List[str]) -> None:
        doc_freq: Dict[str, int] = {}
        for doc in documents:
            for term in set(_tokenize(doc)):
                doc_freq[term] = doc_freq.get(term, 0) + 1

        terms = sorted(doc_freq.keys())
        self._vocab = {term: i for i, term in enumerate(terms)}
        n_docs = len(documents)
        self._idf = [
            math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0 for term in terms
        ]
        self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._vocab_path), exist_ok=True)
        with open(self._vocab_path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self._vocab, "idf": self._idf}, f)

    def _load(self) -> None:
        with open(self._vocab_path, encoding="utf-8") as f:
            data = json.load(f)
        self._vocab = data["vocab"]
        self._idf = data["idf"]

    @property
    def is_fitted(self) -> bool:
        return bool(self._vocab)

    # -- Chroma EmbeddingFunction protocol -----------------------------------
    def __call__(self, input: List[str]) -> List[List[float]]:
        if not self.is_fitted:
            raise RuntimeError(
                "TfidfEmbeddingFunction was not fitted. Call .fit(corpus_chunks) "
                "before indexing, or make sure the vocab file exists."
            )
        return [self._vectorize(text) for text in input]

    def _vectorize(self, text: str) -> List[float]:
        vec = [0.0] * len(self._vocab)
        counts: Dict[int, int] = {}
        for term in _tokenize(text):
            idx = self._vocab.get(term)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for idx, count in counts.items():
            vec[idx] = count * self._idf[idx]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @staticmethod
    def name() -> str:
        return "tfidf-editorial-demo"

    def get_config(self) -> Dict[str, Any]:
        return {"vocab_path": self._vocab_path}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "TfidfEmbeddingFunction":
        return TfidfEmbeddingFunction(config["vocab_path"])

    @staticmethod
    def validate_config(config: Dict[str, Any]) -> None:
        if "vocab_path" not in config:
            raise ValueError("TfidfEmbeddingFunction config requires 'vocab_path'")
