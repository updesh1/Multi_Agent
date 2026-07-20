"""Tests for deterministic document chunking."""

from rag.chunking import split_document
from rag.models import Document


def test_short_document_produces_one_chunk() -> None:
    chunks = split_document(Document(source="faq.txt", text="Returns take five days."))
    assert len(chunks) == 1
    assert chunks[0].source == "faq.txt"


def test_chunk_identifiers_are_stable() -> None:
    document = Document(source="policy.txt", text="Policy text. " * 100)
    first = split_document(document, chunk_size=200, chunk_overlap=40)
    second = split_document(document, chunk_size=200, chunk_overlap=40)
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]

