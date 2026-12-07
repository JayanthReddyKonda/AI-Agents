import re
from collections.abc import Iterable
from dotenv import load_dotenv,find_dotenv
from pathlib import Path

load_dotenv(find_dotenv())

from langchain_core.documents import Document
from langchain_unstructured import UnstructuredLoader

DATE_RE = re.compile(r"^[A-Z][a-z]+ \d{1,2}, \d{4} \([A-Za-z]+\)$")

# Matches URLs even when PDF line-wrapping inserts spaces inside "https://"
URL_PATTERN = r"h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/[^)]+"
URL_IN_PARENS_RE = re.compile(rf"\(\s*({URL_PATTERN})\s*\)")

# Splits right after a URL's ')' when normal text (not another source like '(Reuters)') follows
AFTER_URL_SPLIT_RE = re.compile(rf"(\(\s*{URL_PATTERN}\s*\))\s+(?=[^(\s])")

CATEGORIES = frozenset({
    "Armed conflicts and attacks",
    "Arts and culture",
    "Business and economy",
    "Disasters and accidents",
    "Health and environment",
    "International relations",
    "Law and crime",
    "Politics and elections",
    "Science and technology",
    "Sports",
})


def _should_merge_with_previous(prev: str, current: str) -> bool:
    """Detect when a PDF page break cut an element mid-URL or mid-sentence."""
    has_unclosed_paren = prev.count("(") > prev.count(")")
    continues_sentence = current[0].islower() and not prev.endswith((".", ")"))
    return has_unclosed_paren or continues_sentence


def _normalize_elements(raw_texts: Iterable[str]) -> list[str]:
    """Heal page-break splits and separate topics/events glued after a URL."""
    stitched: list[str] = []
    for raw in raw_texts:
        text = " ".join(raw.split())
        if not text:
            continue

        if stitched and _should_merge_with_previous(stitched[-1], text):
            stitched[-1] = f"{stitched[-1]} {text}"
        else:
            stitched.append(text)

    separated: list[str] = []
    for line in stitched:
        split_lines = AFTER_URL_SPLIT_RE.sub(r"\1\n", line).splitlines()
        for part in split_lines:
            cleaned = part.strip()
            if cleaned:
                separated.append(cleaned)

    return separated


def _extract_body_and_urls(text: str) -> tuple[str, list[str]]:
    """Repair wrapped URLs, remove them from the text, and return (body, urls)."""
    urls = [
        re.sub(r"\s+", "", match.group(1))
        for match in URL_IN_PARENS_RE.finditer(text)
    ]
    body = " ".join(URL_IN_PARENS_RE.sub("", text).split())
    return body, urls


def _is_orphan_citation(body: str) -> bool:
    """True when a line only holds a publisher tag like '(Policypress)' with no news text."""
    text_without_tags = re.sub(r"\([^)]*\)", "", body).strip()
    return not text_without_tags


def _build_document(
    body: str,
    urls: list[str],
    source: str,
    date: str,
    category: str,
    topics: list[str],
) -> Document:
    """Format a single atomic news event with contextual headers and metadata."""
    topic_path = " > ".join(topics)

    header_parts = [f"Date: {date}", f"Category: {category}"]
    if topic_path:
        header_parts.append(f"Topic: {topic_path}")

    header = " | ".join(header_parts)
    return Document(
        page_content=f"{header}\n{body}",
        metadata={
            "source": source,
            "date": date,
            "category": category,
            "topic": topic_path,
            "urls": urls,
        },
    )


def load_event_chunks(pdf_path: Path) -> list[Document]:
    """Load a Wikipedia Current Events PDF into one clean, contextual Document per event."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = UnstructuredLoader(file_path=str(pdf_path))
    elements = _normalize_elements(doc.page_content for doc in loader.lazy_load())

    chunks: list[Document] = []
    current_date = ""
    current_category = ""
    topics: list[str] = []
    reset_topics_on_next = False

    for text in elements:
        if DATE_RE.match(text):
            current_date = text
            current_category = ""
            topics.clear()
            reset_topics_on_next = False
            continue

        if not current_date:
            continue

        if text in CATEGORIES:
            current_category = text
            topics.clear()
            reset_topics_on_next = False
            continue

        if URL_IN_PARENS_RE.search(text):
            body, urls = _extract_body_and_urls(text)
            if not _is_orphan_citation(body):
                chunks.append(
                    _build_document(body, urls, pdf_path.name, current_date, current_category, topics)
                )
            reset_topics_on_next = True
            continue

        if reset_topics_on_next:
            topics.clear()
            reset_topics_on_next = False
        topics.append(text)

    return chunks


if __name__ == "__main__":
    pdf_file = Path("/home/jayanth/CODE/AI-Agents/RAG/Data/December_2026 1-6 Days.pdf")
    chunks = load_event_chunks(pdf_file)
    print(f"Total Chunks: {len(chunks)}")