from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(find_dotenv())

LLM_MODEL = "google_genai:gemini-3.5-flash-lite"

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant for question-answering tasks. "
        "Answer the question accurately and concisely in three sentences maximum.",
    ),
    ("human", "{question}"),
])


if __name__ == "__main__":
    model = init_chat_model(LLM_MODEL)
    chain = (PROMPT | model | StrOutputParser()).with_config({"run_name": "direct_llm_qa"})

    questions = [
        "What happened to the pilot who dropped political leaflets over Havana, and what nationality was he?",
        "How many seats is India expanding its Lok Sabha to, and which legislative bodies had approved the bill by December 3?",
        "Compare the prison sentences of South Korea's former president Yoon Suk Yeol and former first lady Kim Keon Hee.",
    ]

    for question in questions:
        answer = chain.invoke({"question": question})
        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")