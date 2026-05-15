from pypdf import PdfReader


def parse_file(file_bytes: bytes, filename: str) -> str:
    if filename.endswith(".pdf"):
        return _parse_pdf(file_bytes)
    return file_bytes.decode("utf-8")


def _parse_pdf(file_bytes: bytes) -> str:
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)
