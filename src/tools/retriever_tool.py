"""
RAG retriever tool.

Wraps a persistent Chroma collection built from data/corpus/*.txt.
Exposed as:
  1. a plain Python callable (used directly by the LangGraph nodes)
  2. an MCP tool (see src/tools/mcp_server.py) so the same retriever can be
     plugged into any MCP-compatible agent host, not just this project's
     own graph.

Uses a small in-house TF-IDF embedding function (see tfidf_embedding.py) so
the whole project builds and runs fully offline, deterministically, and
transparently - swap `embedding_function` for a real multilingual sentence
embedder for production-scale semantic retrieval (see docs/architecture.md).
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import List

import chromadb

from src.tools.tfidf_embedding import TfidfEmbeddingFunction, _tokenize

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "corpus")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "..", ".chroma_index")


@dataclass
class RetrievedDocument:
    source_id: str
    text: str
    score: float


def _chunk(text: str, max_len: int = 400) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > max_len and current:
            chunks.append(current.strip())
            current = ""
        current += s + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks


class Retriever:
    """Builds (once) and queries a persistent Chroma collection of the demo corpus."""

    def __init__(self, corpus_dir: str = CORPUS_DIR, index_dir: str = INDEX_DIR):
        self._corpus_dir = corpus_dir
        self._index_dir = index_dir
        self._vocab_path = os.path.join(index_dir, "tfidf_vocab.json")
        self._embedding_fn = TfidfEmbeddingFunction(self._vocab_path)
        self._client = chromadb.PersistentClient(path=index_dir)

        needs_build = not self._embedding_fn.is_fitted
        if needs_build:
            self._fit_embedding_fn()

        self._collection = self._client.get_or_create_collection(
            name="editorial_corpus",
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._build_index()

    def _iter_corpus_chunks(self):
        for path in sorted(glob.glob(os.path.join(self._corpus_dir, "*.txt"))):
            source_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for i, chunk in enumerate(_chunk(text)):
                yield source_id, i, chunk

    def _fit_embedding_fn(self) -> None:
        chunks = [c for _, _, c in self._iter_corpus_chunks()]
        self._embedding_fn.fit(chunks)

    def _build_index(self) -> None:
        ids, docs, metadatas = [], [], []
        for source_id, i, chunk in self._iter_corpus_chunks():
            ids.append(f"{source_id}::{i}")
            docs.append(chunk)
            metadatas.append({"source_id": source_id})
        if ids:
            self._collection.add(ids=ids, documents=docs, metadatas=metadatas)

    def query(self, text: str, k: int = 3) -> List[RetrievedDocument]:
        result = self._collection.query(query_texts=[text], n_results=k)
        out: List[RetrievedDocument] = []
        if not result["ids"] or not result["ids"][0]:
            return out
        for i, doc_id in enumerate(result["ids"][0]):
            distance = result["distances"][0][i]
            metadata = result["metadatas"][0][i]
            out.append(
                RetrievedDocument(
                    source_id=metadata["source_id"],
                    text=result["documents"][0][i],
                    score=1 - distance,
                )
            )
        return out

    def rebuild(self) -> None:
        """Force a full re-index (used by scripts/build_index.py)."""
        self._client.delete_collection("editorial_corpus")
        self._fit_embedding_fn()
        self._collection = self._client.get_or_create_collection(
            name="editorial_corpus",
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._build_index()


_retriever_singleton: "Retriever | None" = None


def get_retriever() -> Retriever:
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = Retriever()
    return _retriever_singleton


def retrieve_evidence(claim: str, k: int = 3) -> List[RetrievedDocument]:
    """Public tool function used by the research agent (and by the MCP server)."""
    return get_retriever().query(claim, k=k)
