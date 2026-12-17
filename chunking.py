"""PDF text extraction and token-based chunking."""
from pypdf import PdfReader


def extract_pages(file) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for every page that contains text."""
    reader = PdfReader(file)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password protected. Upload an unlocked copy.")
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((number, text))
    return pages


def chunk_pages(pages, tokenizer, size: int = 350, overlap: int = 60) -> list[dict]:
    """Split each page into overlapping windows of `size` tokens."""
    chunks = []
    for number, text in pages:
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        for start in range(0, len(offsets), size - overlap):
            window = offsets[start:start + size]
            # Slice the original text so casing and spacing are preserved.
            chunks.append({"page": number, "text": text[window[0][0]:window[-1][1]]})
            if start + size >= len(offsets):
                break
    return chunks
