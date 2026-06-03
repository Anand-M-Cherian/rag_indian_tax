import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DATA_FILE = "data.txt"
FAISS_DIR = "./faiss_index"


def ingest():
    print(f"Loading '{DATA_FILE}' ...")
    loader = TextLoader(DATA_FILE, encoding="utf-8")
    documents = loader.load()

    print("Splitting into chunks ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    print(f"  -> {len(chunks)} chunks created")

    print("Generating embeddings and saving FAISS index ...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_DIR)
    print(f"  -> Saved to '{FAISS_DIR}'")
    print("Ingestion complete.")


if __name__ == "__main__":
    ingest()
