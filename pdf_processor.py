"""
PDF Validation & Reading-Order Text Extraction for KnowBound.

Rejects:
  - Unsupported file types (non-.pdf or missing %PDF- magic header)
  - Missing or empty files
  - Corrupted / unreadable PDF streams
  - Password-protected / encrypted PDFs
  - Image-only scanned PDFs (no extractable text layer)
  - Documents with insufficient educational text

Uses `pypdf` when installed and includes a pure-Python fallback parser
supporting FlateDecode compressed streams and BT/ET text operators so the
pipeline works out-of-the-box even in minimal Python environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import zlib

from config import MIN_EXTRACTED_CHARS


class PDFValidationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class PDFExtractionResult:
    filename: str
    sha256: str
    page_count: int
    text: str
    paragraphs: list[str]


def normalize_for_grounding(text: str) -> str:
    """Normalize whitespace and case for verbatim grounding checks."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _normalize_text(raw_text: str) -> str:
    # Fix common hyphenated line wraps across lines
    text = re.sub(r"-\s*\n\s*", "", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    # Preserve paragraph breaks while joining soft-wrapped lines
    paragraphs: list[str] = []
    buf: list[str] = []
    for line in lines:
        if not line:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
        else:
            buf.append(line)
    if buf:
        paragraphs.append(" ".join(buf))
    return "\n\n".join(paragraphs).strip()


def _decode_pdf_literal(literal: str) -> str:
    out: list[str] = []
    i = 0
    n = len(literal)
    while i < n:
        ch = literal[i]
        if ch == "\\" and i + 1 < n:
            nxt = literal[i + 1]
            if nxt in ("n", "r", "t", "b", "f"):
                mapping = {"n": "\n", "r": " ", "t": "\t", "b": "", "f": "\n"}
                out.append(mapping[nxt])
                i += 2
                continue
            elif nxt in ("\\", "(", ")"):
                out.append(nxt)
                i += 2
                continue
            elif nxt.isdigit():
                oct_digits = literal[i + 1 : i + 4]
                if re.fullmatch(r"[0-7]{1,3}", oct_digits):
                    out.append(chr(int(oct_digits, 8)))
                    i += 1 + len(oct_digits)
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_text_from_content_stream(stream_text: str) -> str:
    # Collect text blocks inside BT ... ET in reading order
    chunks: list[str] = []
    blocks = re.findall(r"\bBT\b(.*?)\bET\b", stream_text, flags=re.DOTALL)
    if not blocks:
        blocks = [stream_text]

    for block in blocks:
        # Match either [(...) -120 (...)] TJ or (...) Tj / ' / "
        for match in re.finditer(
            r"\[((?:[^\[\]]|\([^)]*\))*)\]\s*TJ|\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*(?:Tj|'|\"|\n)",
            block,
            flags=re.DOTALL,
        ):
            if match.group(1) is not None:
                arr = match.group(1)
                parts = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr)
                if parts:
                    chunks.append("".join(_decode_pdf_literal(p) for p in parts))
            elif match.group(2) is not None:
                chunks.append(_decode_pdf_literal(match.group(2)))

        # Treat T* / TD / Td as line separation hints
        if chunks and not chunks[-1].endswith("\n"):
            chunks.append("\n")

    return " ".join(chunks)


def _extract_with_pypdf(raw_bytes: bytes) -> tuple[int, str, bool]:
    from pypdf import PdfReader  # type: ignore
    import io

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except Exception as exc:
        raise PDFValidationError(
            "CORRUPTED_PDF",
            f"Unable to parse PDF structure: {exc}",
        ) from exc

    if getattr(reader, "is_encrypted", False):
        raise PDFValidationError(
            "PASSWORD_PROTECTED",
            "This PDF is password-protected or encrypted. Please remove the password and upload an unlocked PDF.",
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFValidationError(
            "CORRUPTED_PDF",
            "The PDF contains zero readable pages.",
        )

    has_images = False
    page_texts: list[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
            page_texts.append(txt)
            if getattr(page, "images", None):
                if len(page.images) > 0:
                    has_images = True
        except Exception:
            continue

    combined = "\n\n".join(t for t in page_texts if t.strip())
    return page_count, combined, has_images


def _extract_with_stdlib_fallback(raw_bytes: bytes) -> tuple[int, str, bool]:
    # Check basic trailer / EOF integrity
    if b"%PDF-" not in raw_bytes[:1024]:
        raise PDFValidationError(
            "INVALID_FILE",
            "File does not start with a valid %PDF- header.",
        )

    if b"%%EOF" not in raw_bytes[-4096:] and b"endobj" not in raw_bytes:
        raise PDFValidationError(
            "CORRUPTED_PDF",
            "PDF appears truncated or corrupted (missing PDF object trailer / %%EOF).",
        )

    # Detect encryption dictionary
    if re.search(rb"/Encrypt\s+(\d+\s+\d+\s+R|<<)", raw_bytes):
        raise PDFValidationError(
            "PASSWORD_PROTECTED",
            "This PDF is password-protected or encrypted (/Encrypt marker detected). Please upload an unencrypted PDF.",
        )

    # Estimate page count from /Type /Page objects
    page_matches = re.findall(rb"/Type\s*/Page\b(?!s)", raw_bytes)
    page_count = max(1, len(page_matches))

    has_images = bool(re.search(rb"/Subtype\s*/Image\b", raw_bytes))

    # Extract streams (FlateDecode or uncompressed)
    extracted_parts: list[str] = []
    stream_pattern = re.compile(rb"(<<.*?>>)\s*stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
    found_streams = list(stream_pattern.finditer(raw_bytes))

    if not found_streams and b"stream" in raw_bytes:
        raise PDFValidationError(
            "CORRUPTED_PDF",
            "PDF contains malformed stream blocks that could not be decoded.",
        )

    for match in found_streams:
        header = match.group(1)
        payload = match.group(2)

        # Skip raw image binary streams
        if b"/Subtype /Image" in header or b"/Subtype/Image" in header:
            has_images = True
            continue

        decoded_bytes = payload
        if b"/FlateDecode" in header:
            try:
                decoded_bytes = zlib.decompress(payload)
            except zlib.error:
                # Some PDFs include trailing whitespace before endstream
                try:
                    decoded_bytes = zlib.decompress(payload.rstrip(b"\r\n "))
                except zlib.error:
                    continue

        decoded_text = decoded_bytes.decode("latin-1", errors="ignore")
        if "BT" in decoded_text or "Tj" in decoded_text or "TJ" in decoded_text:
            text_chunk = _extract_text_from_content_stream(decoded_text)
            if text_chunk.strip():
                extracted_parts.append(text_chunk)

    combined = "\n\n".join(extracted_parts)
    return page_count, combined, has_images


def validate_and_extract_pdf(pdf_path: str | Path) -> PDFExtractionResult:
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise PDFValidationError("FILE_NOT_FOUND", f"PDF file not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise PDFValidationError(
            "INVALID_EXTENSION",
            f"Unsupported file extension '{path.suffix}'. Please upload a .pdf file.",
        )

    raw_bytes = path.read_bytes()
    if len(raw_bytes) == 0:
        raise PDFValidationError("EMPTY_FILE", "Uploaded PDF file is empty (0 bytes).")

    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(
            "INVALID_FILE",
            "Unsupported or corrupted file: missing %PDF- signature.",
        )

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    used_pypdf = False
    try:
        import pypdf  # type: ignore  # noqa: F401
        used_pypdf = True
    except ImportError:
        used_pypdf = False

    if used_pypdf:
        page_count, raw_text, has_images = _extract_with_pypdf(raw_bytes)
    else:
        page_count, raw_text, has_images = _extract_with_stdlib_fallback(raw_bytes)

    normalized = _normalize_text(raw_text)
    alnum_count = len(re.findall(r"[A-Za-z0-9]", normalized))

    if alnum_count == 0 or len(normalized) < MIN_EXTRACTED_CHARS:
        if has_images or alnum_count < 20:
            raise PDFValidationError(
                "IMAGE_ONLY_SCANNED",
                "No readable text layer found. This PDF appears to be an image-only or scanned document. Please provide a text-based PDF.",
            )
        raise PDFValidationError(
            "INSUFFICIENT_TEXT",
            f"Extracted text is too short ({len(normalized)} chars; minimum {MIN_EXTRACTED_CHARS} required) to generate educational questions.",
        )

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    return PDFExtractionResult(
        filename=path.name,
        sha256=sha256,
        page_count=page_count,
        text=normalized,
        paragraphs=paragraphs,
    )
