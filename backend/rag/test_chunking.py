"""Dependency-light tests for document chunking."""

from rag.chunking import normalize_text, split_document
from rag.models import Document


def test_normalize_text() -> None:
    assert normalize_text("Hello    world\n\n\nAgain") == "Hello world\n\nAgain"


def test_short_document_creates_one_chunk() -> None:
    chunks = split_document(Document(source="faq.txt", text="Refunds take five days."))
    assert len(chunks) == 1
    assert chunks[0].source == "faq.txt"
    assert chunks[0].position == 0


def test_long_document_creates_overlapping_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(300))
    chunks = split_document(
        Document(source="manual.txt", text=text), chunk_size=200, chunk_overlap=40
    )
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


def test_chunk_ids_are_stable() -> None:
    document = Document(source="policy.txt", text="A" * 250)
    first = split_document(document, chunk_size=150, chunk_overlap=20)
    second = split_document(document, chunk_size=150, chunk_overlap=20)
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]

