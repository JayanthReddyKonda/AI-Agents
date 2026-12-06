from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter



file_paths = ["/home/jayanth/CODE/AI-Agents/RAG/Data/Profile.pdf"]

loader = UnstructuredLoader(file_path=file_paths)

docs = []

# For large datasets, lazily load documents
for document in loader.lazy_load():
    docs.append(document.page_content)
    print(document.page_content)


# Recommended default for generic text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,  # ~10-20% of chunk size
    add_start_index=True,  # records each chunk's start offset in metadata
)
chunks = splitter.split_documents(docs)