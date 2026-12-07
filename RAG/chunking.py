import re
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv(find_dotenv())

# Matches parenthesized URLs even when PDF wrapping splits "https://" across spaces/lines
URL_IN_PARENS_RE = re.compile(r"\s*\(\s*h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/[^)]+\s*\)")


def clean_text(text: str) -> str:
    """Remove wrapped PDF URLs and extra blank lines while keeping paragraph breaks."""
    without_urls = URL_IN_PARENS_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", without_urls).strip()


def load_and_chunk_pdf(pdf_path: Path,chunk_size: int = 2000,chunk_overlap: int = 200) -> list[Document]:
    """Load a PDF as a single cleaned document and split it into overlapping chunks."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = UnstructuredLoader(file_path=str(pdf_path),chunking_strategy="basic",max_characters=100000)
    docs = loader.load()

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


if __name__ == "__main__":
    pdf_file = Path("/home/jayanth/CODE/AI-Agents/RAG/Data/December_2026 1-6 Days.pdf")
    chunks = load_and_chunk_pdf(pdf_file)

    print(f"Total chunks: {len(chunks)}\n")
    for i, chunk in enumerate(chunks[:20], start=1):
        print(f"--- Chunk {i} ({len(chunk.page_content)} chars) ---")
        print(chunk.page_content)