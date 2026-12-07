import os 
from pinecone import Pinecone,ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import find_dotenv,load_dotenv

load_dotenv(find_dotenv())


pc = Pinecone()


index_name = "langchain-rag"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=3072,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")


vector_store = PineconeVectorStore(index=index, embedding=embeddings)