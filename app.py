import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------------------------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI • Open-Source RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 2. Custom CSS: Vibrant Colors, Glassmorphism, Animations & Responsive UI
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #6366f1;
    --primary-bright: #818cf8;
    --secondary: #06b6d4;
    --accent: #ec4899;
    --bg-dark: #0f172a;
    --card-bg: rgba(30, 41, 59, 0.72);
    --card-border: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
}

/* Global Font & Animated Ambient Background */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.18) 0%, transparent 40%),
                radial-gradient(circle at 90% 10%, rgba(236, 72, 153, 0.15) 0%, transparent 38%),
                radial-gradient(circle at 50% 90%, rgba(6, 182, 212, 0.16) 0%, transparent 45%),
                linear-gradient(135deg, #0b1120 0%, #0f172a 50%, #111827 100%);
    background-attachment: fixed;
    color: var(--text-main);
}

/* Keyframe Animations */
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(16px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
    50% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(120deg, rgba(99, 102, 241, 0.25), rgba(236, 72, 153, 0.20), rgba(6, 182, 212, 0.25));
    background-size: 220% 220%;
    animation: gradientShift 10s ease infinite, fadeInUp 0.6s ease-out;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 20px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.4rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 18px 40px -15px rgba(0, 0, 0, 0.45);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(129, 140, 248, 0.4);
    color: #c7d2fe;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    display: inline-block;
    animation: pulseGlow 2s infinite;
}

.hero-title {
    font-size: clamp(1.7rem, 3.5vw, 2.55rem);
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 0.5rem 0;
    background: linear-gradient(90deg, #ffffff 0%, #c7d2fe 45%, #67e8f9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: clamp(0.92rem, 1.4vw, 1.05rem);
    margin: 0;
    max-width: 720px;
}

/* KPI Stat Grid */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 1rem;
    margin-bottom: 1.4rem;
    animation: fadeInUp 0.75s ease-out;
}

.stat-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    backdrop-filter: blur(12px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.stat-card:hover {
    transform: translateY(-4px);
    border-color: rgba(129, 140, 248, 0.55);
    box-shadow: 0 12px 28px -10px rgba(99, 102, 241, 0.35);
}

.stat-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.stat-value {
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.96) 0%, rgba(17, 24, 39, 0.96) 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

/* Vibrant Buttons */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.25s ease !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%) !important;
    background-size: 200% auto !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 8px 20px -6px rgba(99, 102, 241, 0.65) !important;
}

.stButton > button[kind="primary"]:hover {
    background-position: right center !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 26px -6px rgba(236, 72, 153, 0.6) !important;
}

.stButton > button:hover {
    transform: translateY(-1px);
}

/* Chat Messages Animation & Glass Effect */
div[data-testid="stChatMessage"] {
    background: rgba(30, 41, 59, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.75rem;
    backdrop-filter: blur(10px);
    animation: fadeInUp 0.38s ease-out;
}

/* Empty State Onboarding Cards */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 1rem;
    margin: 1rem 0 1.6rem 0;
    animation: fadeInUp 0.85s ease-out;
}

.feature-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 1.2rem;
    backdrop-filter: blur(10px);
    transition: transform 0.25s ease, border-color 0.25s ease;
}

.feature-card:hover {
    transform: translateY(-4px);
    border-color: rgba(6, 182, 212, 0.55);
}

.feature-icon {
    font-size: 1.6rem;
    margin-bottom: 0.5rem;
}

.feature-title {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.25rem;
}

.feature-desc {
    font-size: 0.88rem;
    color: #94a3b8;
    line-height: 1.45;
}

/* Expander styling */
div[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(99, 102, 241, 0.28);
    border-radius: 12px;
    overflow: hidden;
}

/* Mobile Responsiveness */
@media (max-width: 768px) {
    .hero-card {
        padding: 1.25rem 1.25rem;
        border-radius: 16px;
    }
    .stats-grid {
        grid-template-columns: repeat(2, 1fr);
        gap: 0.7rem;
    }
    .stat-card {
        padding: 0.8rem 0.9rem;
    }
    div[data-testid="stChatMessage"] {
        padding: 0.75rem 0.85rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. Sidebar: API Key, Model Selection & PDF Upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ DocuMind Control Panel")
    st.caption("Configure your open-source RAG pipeline.")

    # Auto-load API key from Streamlit secrets or environment variable if set
    default_api_key = ""
    try:
        default_api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    except Exception:
        default_api_key = os.getenv("GROQ_API_KEY", "")

    groq_api_key = st.text_input(
        "🔑 Groq API Key",
        value=default_api_key,
        type="password",
        placeholder="gsk_...",
        help="Get your free API key at https://console.groq.com/keys",
    )

    model_name = st.selectbox(
        "🧠 Open-Source Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
        index=0,
        help="llama-3.3-70b-versatile is best for deep reasoning; llama-3.1-8b-instant is ultra-fast.",
    )

    st.divider()
    st.markdown("### 📂 Document Upload")
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    process_button = st.button("🚀 Process & Index PDF", type="primary", use_container_width=True)

    st.divider()
    with st.expander("🔧 Advanced RAG Settings", expanded=False):
        chunk_size = st.slider("Chunk Size (chars)", 300, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 50, 500, 200, 50)
        top_k = st.slider("Retrieved Chunks (k)", 1, 8, 4, 1)

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# 4. Cached Embedding Model (loaded once for fast performance)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading open-source embedding model (all-MiniLM-L6-v2)...")
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

# ---------------------------------------------------------------------------
# 5. Core RAG Pipeline: Extract -> Chunk -> Embed -> Store in FAISS
# ---------------------------------------------------------------------------
def build_vector_store(pdf_bytes: bytes, chunk_size: int, chunk_overlap: int):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        if not documents:
            raise ValueError("No extractable text found in the uploaded PDF.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = text_splitter.split_documents(documents)

        embeddings = load_embeddings()
        vector_store = FAISS.from_documents(chunks, embeddings)
        return vector_store, len(documents), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

# ---------------------------------------------------------------------------
# 6. Session State
# ---------------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None

# ---------------------------------------------------------------------------
# 7. Process PDF Action
# ---------------------------------------------------------------------------
if process_button:
    if not uploaded_file:
        st.sidebar.warning("Please upload a PDF file first.")
    else:
        with st.spinner("Extracting text, chunking, creating embeddings & building FAISS index..."):
            try:
                pdf_bytes = uploaded_file.getvalue()
                vs, num_pages, num_chunks = build_vector_store(
                    pdf_bytes, chunk_size, chunk_overlap
                )
                st.session_state.vector_store = vs
                st.session_state.doc_stats = (uploaded_file.name, num_pages, num_chunks)
                st.session_state.messages = []
                st.sidebar.success(f"Indexed {num_pages} pages into {num_chunks} chunks!")
                st.toast(f"Ready! {uploaded_file.name} indexed into FAISS.", icon="✅")
            except Exception as e:
                st.sidebar.error(f"Error processing PDF: {e}")

# ---------------------------------------------------------------------------
# 8. Hero Banner & Live KPI Cards
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-card">
    <div class="hero-badge"><span class="status-dot"></span> 100% Open-Source RAG Engine</div>
    <h1 class="hero-title">DocuMind AI • Chat with your PDF</h1>
    <p class="hero-subtitle">
        Upload any PDF document to extract, chunk, embed with <strong>HuggingFace</strong>, index inside
        <strong>FAISS</strong>, and query in real time using ultra-fast open-source models on <strong>Groq</strong>.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

if st.session_state.doc_stats:
    fname, npages, nchunks = st.session_state.doc_stats
    status_text = "Indexed"
else:
    fname, npages, nchunks = "No file yet", 0, 0
    status_text = "Waiting"

st.markdown(
    f"""
<div class="stats-grid">
    <div class="stat-card">
        <div class="stat-label">Active Document</div>
        <div class="stat-value" title="{fname}">{fname}</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Total Pages</div>
        <div class="stat-value">{npages}</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">FAISS Chunks</div>
        <div class="stat-value">{nchunks}</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Pipeline Status</div>
        <div class="stat-value">{status_text}</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Onboarding cards before a PDF is processed
if st.session_state.vector_store is None:
    st.markdown(
        """
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon">1️⃣</div>
        <div class="feature-title">Upload & Extract</div>
        <div class="feature-desc">Drop your PDF in the sidebar and click <strong>Process & Index PDF</strong> to extract page text.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">2️⃣</div>
        <div class="feature-title">Embed & Store</div>
        <div class="feature-desc">Chunks are embedded with <code>all-MiniLM-L6-v2</code> and stored in an open-source <strong>FAISS</strong> index.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">3️⃣</div>
        <div class="feature-title">Ask Anything</div>
        <div class="feature-desc">Get grounded, source-cited answers powered by <strong>Groq</strong> open-weight models.</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 9. Chat History & Input
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg["role"] == "user" else "⚡"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask a question about your uploaded PDF..."):
    if not groq_api_key:
        st.warning("Please enter your **Groq API Key** in the sidebar.")
        st.stop()
    if st.session_state.vector_store is None:
        st.warning("Please upload a PDF and click **Process & Index PDF** first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="⚡"):
        with st.spinner("Searching FAISS & generating answer..."):
            try:
                retriever = st.session_state.vector_store.as_retriever(
                    search_kwargs={"k": top_k}
                )
                source_docs = retriever.invoke(user_query)

                prompt = ChatPromptTemplate.from_template(
                    """You are a helpful AI assistant. Answer the user's question accurately
using ONLY the provided context from the PDF document.
If the answer cannot be found in the context, say "I couldn't find that information in the uploaded document."

Context:
{context}

Question: {question}

Answer:"""
                )

                llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name=model_name,
                    temperature=0.2,
                )

                rag_chain = (
                    {"context": retriever | format_docs, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                answer = rag_chain.invoke(user_query)
                st.markdown(answer)

                with st.expander("🔍 View Retrieved Source Chunks"):
                    for idx, doc in enumerate(source_docs, start=1):
                        page = doc.metadata.get("page", "N/A")
                        page_display = page + 1 if isinstance(page, int) else page
                        st.markdown(f"**Chunk {idx} • Page {page_display}**")
                        st.write(doc.page_content)
                        if idx < len(source_docs):
                            st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Error generating response: {e}")
