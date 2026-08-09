import os

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import Chroma

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings
)


load_dotenv()

DATA_PATH = "data"
DB_PATH = "chroma_db"


def create_vector_db():

    print("Loading PDF files...")

    loader = PyPDFDirectoryLoader(DATA_PATH)

    documents = loader.load()

    print(f"Loaded {len(documents)} pages.")

    # ==============================
    # Split PDF into chunks
    # ==============================

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # ==============================
    # Current Gemini Embeddings
    # ==============================

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2"
    )

    # ==============================
    # Create Chroma Database
    # ==============================

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print("Vector database created successfully!")


if __name__ == "__main__":
    create_vector_db()