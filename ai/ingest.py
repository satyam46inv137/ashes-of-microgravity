"""Rebuild the NASA paper index used by /rag.

Needs the optional packages from requirements-rag.txt (chromadb and
sentence-transformers). Run this after adding or changing PDFs in ai/papers/.
"""

from __future__ import annotations

import sys


def main() -> int:
    from ai.rag import NASAKnowledgeBase

    print("Rebuilding index from ai/papers/. This can take a few minutes.")
    try:
        kb = NASAKnowledgeBase(force_reingest=True)
    except ImportError as e:
        print("Missing RAG packages. Run: pip install -r requirements-rag.txt")
        print(f"Import error: {e}")
        return 1
    print(f"Done. Collection has {kb.collection.count()} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
