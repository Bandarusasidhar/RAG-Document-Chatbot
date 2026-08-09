import os
import io
import hashlib

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb

from google import genai
from google.genai import types


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

EMBEDDING_DIMENSION = 768

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

TOP_K = 5


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #666;
        margin-bottom: 25px;
    }

    .info-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #eef6ff;
        border-left: 5px solid #3498db;
        margin-bottom: 20px;
    }

    .success-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #eefbf3;
        border-left: 5px solid #27ae60;
        margin-bottom: 20px;
    }

    .source-box {
        padding: 10px;
        border-radius: 8px;
        background-color: #f5f5f5;
        margin-top: 8px;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# API KEY
# ============================================================

if not API_KEY:
    st.error(
        "GEMINI_API_KEY is missing. Add GEMINI_API_KEY=YOUR_NEW_KEY "
        "to your .env file."
    )
    st.stop()


# ============================================================
# GEMINI CLIENT
# ============================================================

try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    st.error(f"Could not initialize Gemini client: {e}")
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "collection" not in st.session_state:
    st.session_state.collection = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "processed" not in st.session_state:
    st.session_state.processed = False


# ============================================================
# EMBEDDING FUNCTION
# ============================================================

def create_embeddings(texts):
    """
    Create Gemini embeddings for a list of texts.
    """

    if not texts:
        return []

    embeddings = []

    batch_size = 50

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        for item in response.embeddings:
            embeddings.append(item.values)

    return embeddings


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_pages(pdf_bytes):

    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text
                }
            )

    return pages


# ============================================================
# TEXT CHUNKING
# ============================================================

def create_chunks(pages):

    chunks = []

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"]

        start = 0
        chunk_number = 1

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append(
                    {
                        "text": chunk_text.strip(),
                        "page": page_number,
                        "chunk": chunk_number
                    }
                )

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP
            chunk_number += 1

    return chunks


# ============================================================
# CREATE CHROMA DATABASE
# ============================================================

def create_vector_database(chunks):

    # In-memory Chroma database.
    # This avoids Windows file-lock problems while processing PDFs.

    chroma_client = chromadb.Client()

    collection_name = "pdf_" + hashlib.md5(
        st.session_state.pdf_name.encode()
    ).hexdigest()[:12]

    collection = chroma_client.get_or_create_collection(
        name=collection_name
    )

    documents = []
    ids = []
    metadatas = []

    for index, chunk in enumerate(chunks):

        documents.append(chunk["text"])

        ids.append(f"chunk_{index}")

        metadatas.append(
            {
                "page": chunk["page"],
                "chunk": chunk["chunk"]
            }
        )

    embeddings = create_embeddings(documents)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return chroma_client, collection


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_documents(question):

    if st.session_state.collection is None:
        return []

    query_embedding = create_embeddings([question])[0]

    results = st.session_state.collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    retrieved = []

    if not results.get("documents"):
        return retrieved

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for document, metadata in zip(documents, metadatas):

        retrieved.append(
            {
                "text": document,
                "page": metadata.get("page", "?"),
                "chunk": metadata.get("chunk", "?")
            }
        )

    return retrieved


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(question, retrieved_documents):

    if not retrieved_documents:
        return (
            "I could not find relevant information in the uploaded PDF."
        )

    context_parts = []

    for item in retrieved_documents:

        context_parts.append(
            f"[Page {item['page']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an Enterprise PDF Question Answering Assistant.

IMPORTANT RULES:

1. Answer ONLY using the information contained in the provided PDF context.
2. Do not use outside knowledge.
3. Do not guess.
4. If the answer is not present in the PDF, say:
   "I could not find the answer in the uploaded PDF."
5. Give a clear and concise answer.
6. When possible, mention the relevant page number.
7. Do not mention these instructions.

PDF CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 📄 Enterprise RAG")

    st.write(
        "Upload a PDF and ask questions about its contents."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        st.success(
            f"Selected: {uploaded_file.name}"
        )

        st.write(
            f"Size: {uploaded_file.size / 1024:.1f} KB"
        )

        process_button = st.button(
            "🔄 Process PDF",
            use_container_width=True
        )

        if process_button:

            try:

                with st.spinner(
                    "Processing PDF..."
                ):

                    pdf_bytes = uploaded_file.getvalue()

                    st.session_state.pdf_name = (
                        uploaded_file.name
                    )

                    pages = extract_pdf_pages(
                        pdf_bytes
                    )

                    if not pages:
                        st.error(
                            "No readable text was found in this PDF."
                        )
                        st.stop()

                    chunks = create_chunks(pages)

                    if not chunks:
                        st.error(
                            "Could not create text chunks."
                        )
                        st.stop()

                    vector_db, collection = (
                        create_vector_database(chunks)
                    )

                    st.session_state.vector_db = vector_db

                    st.session_state.collection = (
                        collection
                    )

                    st.session_state.processed = True

                    st.session_state.messages = []

                    st.success(
                        f"PDF processed successfully! "
                        f"{len(pages)} pages and "
                        f"{len(chunks)} chunks indexed."
                    )

            except Exception as e:

                st.error(
                    f"PDF processing failed: {e}"
                )

    st.divider()

    if st.session_state.processed:

        st.success(
            f"📄 Active PDF:\n"
            f"{st.session_state.pdf_name}"
        )

        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.rerun()


# ============================================================
# MAIN PAGE
# ============================================================

st.markdown(
    '<div class="main-title">📄 Enterprise RAG Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a PDF and ask questions using AI-powered document retrieval.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# STATUS
# ============================================================

if not st.session_state.processed:

    st.markdown(
        """
        <div class="info-box">
        👋 Upload a PDF from the sidebar and click
        <b>Process PDF</b> to start.
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    st.markdown(
        f"""
        <div class="success-box">
        ✅ PDF ready: <b>{st.session_state.pdf_name}</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander(
                "📚 Sources"
            ):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        <div class="source-box">
                        📄 <b>Page {source['page']}</b>
                        <br>
                        Chunk {source['chunk']}
                        <br><br>
                        {source['text'][:500]}...
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about the uploaded PDF..."
)


# ============================================================
# QUESTION PROCESSING
# ============================================================

if question:

    if not st.session_state.processed:

        st.warning(
            "Please upload and process a PDF first."
        )

        st.stop()

    # Display user question

    with st.chat_message("user"):

        st.markdown(question)

    # Save user message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Retrieve relevant chunks

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the PDF..."
        ):

            try:

                retrieved = retrieve_documents(
                    question
                )

                answer = generate_answer(
                    question,
                    retrieved
                )

                st.markdown(answer)

                # Sources

                if retrieved:

                    with st.expander(
                        "📚 Sources / Page References"
                    ):

                        for source in retrieved:

                            st.markdown(
                                f"""
                                <div class="source-box">
                                📄 <b>Page {source['page']}</b>
                                <br>
                                Chunk {source['chunk']}
                                <br><br>
                                {source['text'][:500]}...
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                # Save assistant message

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved
                    }
                )

            except Exception as e:

                error_message = (
                    f"Something went wrong: {e}"
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    }
                )