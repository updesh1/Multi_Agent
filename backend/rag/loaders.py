"""Load supported knowledge-base documents from disk."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from .models import Document


SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


class DocumentLoadError(RuntimeError):
    pass


def discover_files(directory: Path) -> list[Path]:
    """Return supported files below directory in stable order."""
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES
    )


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(f"Page {page_number}\n{page_text}")
    return "\n\n".join(pages)


def load_document(path: Path, root: Path) -> Document:
    """Load one file and keep a root-relative source name for citations."""
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    if resolved_root not in resolved_path.parents:
        raise DocumentLoadError(f"Document is outside the knowledge-base root: {path}")
    try:
        if resolved_path.suffix.casefold() == ".pdf":
            text = _read_pdf(resolved_path)
        else:
            text = resolved_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        raise DocumentLoadError(f"Could not read {path}: {exc}") from exc
    return Document(
        source=resolved_path.relative_to(resolved_root).as_posix(),
        text=text,
    )


def load_directory(directory: Path) -> tuple[list[Document], list[str]]:
    """Load all supported files while collecting non-fatal errors."""
    documents: list[Document] = []
    errors: list[str] = []
    for path in discover_files(directory):
        try:
            document = load_document(path, directory)
            if document.text.strip():
                documents.append(document)
        except DocumentLoadError as exc:
            errors.append(str(exc))
    return documents, errors

