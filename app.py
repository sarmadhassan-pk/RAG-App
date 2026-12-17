import hashlib
import os

import streamlit as st

import ui
from chunking import chunk_pages, extract_pages
from embedding import Embedder
from generator import MODELS, generate_answer
from retriever import Retriever

st.set_page_config(page_title="Ask your PDF", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model…")
def get_embedder():
    return Embedder()


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.getenv("GROQ_API_KEY")


ui.load_css()
file, model, k = ui.sidebar(MODELS)
api_key = get_api_key() or st.sidebar.text_input("Groq API key", type="password")
st.session_state.setdefault("messages", [])

if not file:
    ui.landing()
    st.stop()

# Build the index once per document, not on every rerun.
file_id = hashlib.sha256(file.getvalue()).hexdigest()
if st.session_state.get("file_id") != file_id:
    try:
        with st.spinner("Reading and indexing your PDF…"):
            embedder = get_embedder()
            chunks = chunk_pages(extract_pages(file), embedder.tokenizer)
            if not chunks:
                raise ValueError("No text found. Scanned PDFs need OCR first.")
            st.session_state.retriever = Retriever(chunks, embedder)
    except Exception as error:
        st.error(f"Could not process this PDF: {error}")
        st.stop()
    st.session_state.file_id = file_id
    st.session_state.messages = []

ui.document_banner(file.name, st.session_state.retriever.chunks)
starter = st.empty()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("hits"):
            ui.show_sources(message["hits"])

question = st.chat_input("Ask about the document")
if not question and not st.session_state.messages:
    with starter.container():
        question = ui.suggestions()
if question:
    starter.empty()
    if not api_key:
        st.error("Add your Groq API key in the sidebar.")
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        hits = st.session_state.retriever.search(question, k)
        try:
            answer = st.write_stream(generate_answer(api_key, model, question, hits))
        except Exception as error:
            st.error(f"Groq request failed: {error}")
            st.stop()
        ui.show_sources(hits)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "hits": hits},
    ]
