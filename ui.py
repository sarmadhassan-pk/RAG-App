"""UI/UX components."""
import html
from pathlib import Path
import streamlit as st

SUGGESTIONS = [
    "What is this document about?",
    "List the key points",
    "What conclusions does it reach?",
]


def load_css():
    css = (Path(__file__).parent / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def landing():
    cards = [
        ("Upload", "Add a text-based PDF from the sidebar."),
        ("Ask", "Type a question in plain language."),
        ("Verify", "Open the source passages and check the page."),
    ]
    items = "".join(f'<div class="card"><b>{t}</b><span>{d}</span></div>' for t, d in cards)
    st.markdown(
        '<div class="hero"><h1>Ask your PDF.<br><mark>See the proof.</mark></h1>'
        "<p>Get answers from your document, with page references you can check.</p></div>"
        f'<div class="cards">{items}</div>',
        unsafe_allow_html=True,
    )


def document_banner(name: str, chunks: list[dict]):
    pages = len({c["page"] for c in chunks})
    st.markdown(
        f'<div class="doc"><b>{html.escape(name)}</b>'
        f"<span>Ready. {pages} pages with text, {len(chunks)} passages indexed.</span></div>",
        unsafe_allow_html=True,
    )


def suggestions():
    """Return the clicked starter question, or None."""
    for column, text in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
        if column.button(text, use_container_width=True):
            return text
    return None


def sidebar(models):
    with st.sidebar:
        st.markdown('<div class="brand">Ask your <span>PDF</span></div>', unsafe_allow_html=True)
        file = st.file_uploader("Your PDF", type="pdf")
        model = st.selectbox("Model", models)
        k = st.slider("Passages per answer", 2, 8, 4)
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
    return file, model, k


def show_sources(hits):
    with st.expander("Source passages"):
        for h in hits:
            st.markdown(f"**Page {h['page']}**, similarity {h['score']:.2f}")
            st.text(h["text"])  # plain text: PDF content is never rendered as markup
