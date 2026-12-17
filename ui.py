"""UI/UX components."""
from pathlib import Path
import streamlit as st


def load_css():
    css = (Path(__file__).parent / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header():
    st.title("Ask your PDF")
    st.caption("Upload a document, ask a question, and check the answer against its pages.")


def sidebar(models):
    with st.sidebar:
        file = st.file_uploader("Your PDF", type="pdf")
        model = st.selectbox("Model", models)
        k = st.slider("Passages per answer", 2, 8, 4)
        if st.button("Clear chat"):
            st.session_state.messages = []
    return file, model, k


def show_sources(hits):
    with st.expander("Source passages"):
        for h in hits:
            st.markdown(f"**Page {h['page']}**, similarity {h['score']:.2f}")
            st.text(h["text"])  # plain text: PDF content is never rendered as markup
