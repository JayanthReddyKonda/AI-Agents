from dotenv import find_dotenv, load_dotenv
from langsmith import traceable

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.runnables import RunnablePassthrough,Runnable
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore


load_dotenv(find_dotenv())

INDEX_NAME = "langchain-rag"

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 3072
LLM_MODEL = "google_genai:gemini-3.5-flash-lite"

def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# Prompt template
PROMPT = ChatPromptTemplate.from_messages([
    (
        SystemMessage,
        """
        You are an assistant for question-answering tasks.
        Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know.
        Use three sentences maximum and keep the answer concise.
        """
    ),
    (
        HumanMessage,
        "Question: {question}\nContext:\n{context}\nAnswer:"
    )
])


def get_vector_retriever(index_name: str = INDEX_NAME,k: int = 3) -> VectorStoreRetriever:
    """Connect to an existing Pinecone index using Gemini embeddings."""
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL,output_dimensionality=EMBEDDING_DIM)
    vector_store = PineconeVectorStore.from_existing_index(index_name=index_name,embedding=embeddings)

    return vector_store.as_retriever(search_type="similarity",search_kwargs={"k": k})

def build_rag_chain(retriever: VectorStoreRetriever,model: BaseChatModel):

    rag_chain = (
        {
            "context": retriever | format_docs,  # sends `question` -> retriever -> format_docs
            "question": RunnablePassthrough(),   # passes `question` straight through unchanged
        }
        | PROMPT | model | StrOutputParser()
    ).with_config({"run_name": "rag_pipeline"})

    return rag_chain


if __name__ == "__main__":

    retriever = get_vector_retriever()
    llm_model = init_chat_model(LLM_MODEL)

    questions = [
        "What happened to the pilot who dropped political leaflets over Havana, and what nationality was he?",
        "How many seats is India expanding its Lok Sabha to, and which legislative bodies had approved the bill by December 3?",
        "Compare the prison sentences of South Korea's former president Yoon Suk Yeol and former first lady Kim Keon Hee."
    ]

    rag_chain = build_rag_chain(retriever=retriever,model=llm_model)

    for question in questions:
        answer = rag_chain.invoke(question)
        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")