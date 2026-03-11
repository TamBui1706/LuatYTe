# src/retrieval/__init__.py
from .embedder import TextEmbedder
from .retriever import FAISSRetriever

__all__ = ["TextEmbedder", "FAISSRetriever"]
