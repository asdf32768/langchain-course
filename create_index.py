import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.getenv("INDEX_NAME")

    if pc.has_index(index_name):
        print(f"Index {index_name} already exists, deleting...")
        pc.delete_index(index_name)

    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    print(f"Index {index_name} created successfully")
