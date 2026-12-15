"""Validate uploaded PDF files and extract their text."""

from dataclasses import dataclass
from tempfile import SpooledTemporaryFile
from typing import BinaryIO

from pypdf import PdfReader

from app.services.page_text import PAGE_TEXT_ENCODING_VERSION, serialize_page_texts

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 64 * 1024
MEMORY_SPOOL_SIZE = 1024 * 1024


class PDFProcessingError(Exception):
    """A PDF validation or extraction error safe to map to an HTTP response."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class PDFPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtraction:
    filename: str
    page_count: int
    text: str
    status: str
    pages: tuple[PDFPage, ...]

    @property
    def stored_text(self) -> str:
        """Keep page boundaries for future reprocessing in the existing text column."""
        return serialize_page_texts([page.text for page in self.pages])

    @property
    def stored_text_version(self) -> int:
        return PAGE_TEXT_ENCODING_VERSION


def extract_pdf_text(
    file: BinaryIO,
    *,
    filename: str | None,
    content_type: str | None,
    max_size: int = MAX_UPLOAD_SIZE,
) -> PDFExtraction:
    """Validate PDF metadata/content and return extracted text and page status."""
    if (
        not filename
        or filename != filename.strip()
        or "/" in filename
        or "\\" in filename
        or len(filename) > 255
    ):
        raise PDFProcessingError(400, "Provide a valid PDF filename.")

    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(415, "Only PDF files are accepted.")

    normalized_content_type = content_type.lower() if content_type else None
    if normalized_content_type and normalized_content_type not in {
        "application/pdf",
        "application/octet-stream",
    }:
        raise PDFProcessingError(415, "Only PDF files are accepted.")

    with SpooledTemporaryFile(max_size=MEMORY_SPOOL_SIZE) as pdf_file:
        file_size = 0
        header = bytearray()

        while chunk := file.read(UPLOAD_CHUNK_SIZE):
            file_size += len(chunk)
            if file_size > max_size:
                raise PDFProcessingError(413, "PDF must be 10 MB or smaller.")

            if len(header) < 1024:
                header.extend(chunk[: 1024 - len(header)])
            pdf_file.write(chunk)

        if file_size == 0:
            raise PDFProcessingError(400, "The uploaded file is empty.")

        if b"%PDF-" not in header:
            raise PDFProcessingError(415, "The uploaded file is not a PDF.")

        pdf_file.seek(0)
        try:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                raise PDFProcessingError(422, "Encrypted PDFs are not supported.")
            page_count = len(reader.pages)
        except PDFProcessingError:
            raise
        except Exception as error:
            raise PDFProcessingError(
                400, "The PDF is invalid or cannot be read."
            ) from error

        pages = []
        page_extraction_failed = False
        for page_number in range(page_count):
            try:
                page_text = reader.pages[page_number].extract_text()
            except Exception:
                page_extraction_failed = True
                page_text = ""

            pages.append(PDFPage(page_number + 1, page_text or ""))

        extracted_text = "\n\n".join(page.text for page in pages if page.text).strip()
        if not extracted_text:
            raise PDFProcessingError(
                422, "The PDF contains no extractable text."
            )

    return PDFExtraction(
        filename=filename,
        page_count=page_count,
        text=extracted_text,
        status="partial" if page_extraction_failed else "extracted",
        pages=tuple(pages),
    )
