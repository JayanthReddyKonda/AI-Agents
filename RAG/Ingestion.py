import re
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from pinecone import Pinecone, ServerlessSpec

load_dotenv(find_dotenv())

INDEX_NAME = "langchain-rag"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 3072
PDF_PATH = Path("/home/jayanth/CODE/AI-Agents/RAG/Data/December_2026 1-6 Days.pdf")

# Matches parenthesized URLs even when PDF wrapping splits "https://" across spaces/lines
URL_IN_PARENS_RE = re.compile(r"\s*\(\s*h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/[^)]+\s*\)")


def clean_text(text: str) -> str:
    """Strip wrapped PDF URLs and collapse extra spaces or blank lines."""
    text = URL_IN_PARENS_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_and_chunk_pdf(pdf_path: Path,chunk_size: int = 1500,chunk_overlap: int = 200,) -> list[Document]:
    """Load, clean via post_processors, and split a PDF into overlapping chunks."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = UnstructuredLoader(
        file_path=str(pdf_path),
        chunking_strategy="basic",
        max_characters=100_000,
        post_processors=[clean_text],
    )
    docs = loader.load()

    for doc in docs:
        doc.metadata = {"source": pdf_path.name}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def get_vector_store(index_name: str = INDEX_NAME) -> PineconeVectorStore:
    """Connect to (or create) the Pinecone index with Gemini embeddings."""
    pc = Pinecone()

    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL,output_dimensionality=EMBEDDING_DIM)
    return PineconeVectorStore(index=pc.Index(index_name), embedding=embeddings)


if __name__ == "__main__":
    chunks = load_and_chunk_pdf(PDF_PATH)
    print(f"Total chunks: {len(chunks)}")

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)