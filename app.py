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
# 2. Clean, Cohesive CSS (Dark Theme + Vibrant Accents, Zero Layout Clashes)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Keep Streamlit's native header/bottom/dropzone clean & dark-compatible */
[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.85) !important;
    backdrop-filter: blur(10px);
}

[data-testid="stBottom"] > div {
    background: rgba(11, 17, 32, 0.92) !important;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
}

.stApp {
    background:
        radial-gradient(circle at 12% 15%, rgba(99, 102, 241, 0.16) 0%, transparent 38%),
        radial-gradient(circle at 88% 12%, rgba(236, 72, 153, 0.14) 0%, transparent 36%),
        radial-gradient(circle at 50% 92%, rgba(6, 182, 212, 0.14) 0%, transparent 42%),
        linear-gradient(160deg, #0b1120 0%, #0f172a 55%, #111827 100%);
    color: #f8fafc;
}

/* Animations */
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pulseDot {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
    50% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
}

/* Hero Card */
.hero-card {
    background: linear-gradient(125deg, rgba(99, 102, 241, 0.22), rgba(139, 92, 246, 0.16), rgba(6, 182, 212, 0.20));
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-radius: 18px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.1rem;
    animation: fadeInUp 0.45s ease-out;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(129, 140, 248, 0.35);
    color: #c7d2fe;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 4px 11px;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}

.status-dot {
    width: 7px;
    height: 7px;
    background: #10b981;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 2s infinite;
}

.hero-title {
    font-size: clamp(1.55rem, 3vw, 2.2rem);
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 0.4rem 0;
    color: #f8fafc;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 0.96rem;
    margin: 0;
    line-height: 1.5;
}

/* 4-Column KPI Row */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.15rem;
    animation: fadeInUp 0.55s ease-out;
}

.stat-card {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.stat-card:hover {
    transform: translateY(-2px);
    border-color: rgba(129, 140, 248, 0.5);
}

.stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 0.3rem;
}

.stat-value {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* 3-Column Feature Cards */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
    animation: fadeInUp 0.65s ease-out;
}

.feature-card {
    background: rgba(30, 41, 59, 0.68);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.feature-card:hover {
    transform: translateY(-2px);
    border-color: rgba(6, 182, 212, 0.45);
}

.step-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    color: #e0e7ff;
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    padding: 2px 9px;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}

.feature-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.3rem;
}

.feature-desc {
    font-size: 0.85rem;
    color: #94a3b8;
    line-height: 1.45;
}

.feature-desc code {
    color: #67e8f9;
    background: rgba(15, 23, 42, 0.75);
    padding: 1px 5px;
    border-radius: 5px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1424;
    border-right: 1px solid rgba(148, 163, 184, 0.15);
}

/* Primary Action Button */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 55%, #ec4899 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 6px 18px -4px rgba(99, 102, 241, 0.55) !important;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 22px -4px rgba(236, 72, 153, 0.55) !important;
}

/* Chat Messages */
div[data-testid="stChatMessage"] {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 0.8rem 1rem;
    animation: fadeInUp 0.3s ease-out;
}

/* Responsive Breakpoints */
@media (max-width: 900px) {
    .stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .feature-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 600px) {
    .hero-card {
        padding: 1.15rem;
    }
    .stats-grid {
        gap: 0.65rem;
    }
    .stat-card {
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
        help="llama-3.3-70b-versatile is best for quality; llama-3.1-8b-instant is ultra-fast.",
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
# 4. Cached Embedding Model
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
# 8. Hero Banner, Live KPIs & Onboarding Cards
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-card">
    <div class="hero-badge"><span class="status-dot"></span> 100% Open-Source RAG Engine</div>
    <h1 class="hero-title">DocuMind AI • Chat with your PDF</h1>
    <p class="hero-subtitle">
        Upload a PDF to extract text, generate embeddings with <strong>HuggingFace</strong>, index in
        <strong>FAISS</strong>, and query using open-source models on <strong>Groq</strong>.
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

if st.session_state.vector_store is None:
    st.markdown(
        """
<div class="feature-grid">
    <div class="feature-card">
        <span class="step-pill">STEP 1</span>
        <div class="feature-title">Upload & Extract</div>
        <div class="feature-desc">Drop your PDF in the sidebar and click <strong>Process & Index PDF</strong> to extract page text.</div>
    </div>
    <div class="feature-card">
        <span class="step-pill">STEP 2</span>
        <div class="feature-title">Embed & Store</div>
        <div class="feature-desc">Chunks are embedded with <code>all-MiniLM-L6-v2</code> and stored in an open-source <strong>FAISS</strong> index.</div>
    </div>
    <div class="feature-card">
        <span class="step-pill">STEP 3</span>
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
