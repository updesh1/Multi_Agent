"""Retrieval-augmented generation utilities."""

from .chunking import normalize_text, split_document, split_documents
from .embeddings import EmbeddingProvider
from .ingestion import IngestionResult, ingest_knowledge_base
from .loaders import SUPPORTED_SUFFIXES, discover_files, load_directory, load_document
from .models import Chunk, Document, SearchResult
from .retrieval import RetrievalConfig, Retriever
from .service import IndexReport, RAGService
from .vector_store import FaissVectorStore, VectorStoreError

__all__ = [
    "Chunk",
    "Document",
    "EmbeddingProvider",
    "FaissVectorStore",
    "IndexReport",
    "IngestionResult",
    "RAGService",
    "RetrievalConfig",
    "Retriever",
    "SUPPORTED_SUFFIXES",
    "SearchResult",
    "VectorStoreError",
    "discover_files",
    "ingest_knowledge_base",
    "load_directory",
    "load_document",
    "normalize_text",
    "split_document",
    "split_documents",
]
