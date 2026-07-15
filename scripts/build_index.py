#!/usr/bin/env python3
"""Force a rebuild of the Chroma index from data/corpus/*.txt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tools.retriever_tool import get_retriever  # noqa: E402

if __name__ == "__main__":
    retriever = get_retriever()
    retriever.rebuild()
    print(f"Index rebuilt with {retriever._collection.count()} chunks.")
