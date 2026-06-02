"""Local retrieval-augmented generation: embed and search a document corpus."""

from .embeddings import Embedder
from .index import RagIndex, chunk_text

__all__ = ["Embedder", "RagIndex", "chunk_text"]
