import re
import unicodedata
import pymupdf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.config import PDF_DIR
from functools import cache


def save_pdf(data, name):
    """Save PDF data to a file."""
    path = PDF_DIR / f"{name}.pdf"
    path.write_bytes(data)
    return path


def clean_text(text):
    """Clean text by removing unwanted characters and normalizing whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_pdf(pdf_path):
    """Read a PDF and return one Langchain Document per page, page number as start/end"""
    pages  = PyMuPDFLoader(str(pdf_path)).load()
    for page in pages:
        page_num = page.metadata['page'] + 1
        page.page_content = clean_text(page.page_content)
        page.metadata = {'start': page_num, 'end': page_num}
    return pages


def load_pdf(path):
    """Read PDF and return chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 150,
        separators= [". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator = "end" # ". " stays with the sentence
    )
    return text_splitter.split_documents(read_pdf(path))  # page metadata copied to every chunk

@cache  # each page is drawn once, then reused
def page_image(pdf_path, page_num):
    """Render one PDF page as a PNG image (for showing in the app)."""
    with pymupdf.open(pdf_path) as doc:
        return doc[page_num - 1].get_pixmap(dpi=110).tobytes("png")


if __name__ == "__main__":
    from core.config import DATA_DIR

    pdf_path = DATA_DIR / "attention.pdf"
    chunks = load_pdf(pdf_path)
    print(f"\nLoaded {len(chunks)} chunks from {pdf_path}:")
    print("Words per chunk:", [len(c.page_content.split()) for c in chunks])
    print("\nFirst chunk:", chunks[0])
    print("\nSecond chunk:", chunks[1])