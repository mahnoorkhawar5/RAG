import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import tempfile
import os

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI PDF Tutor",
    page_icon="📖",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("messages", []),
    ("retriever", None),
    ("doc_name", None),
    ("page_count", 0),
    ("chunk_count", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Prompt ────────────────────────────────────────────────────────────────────
PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI tutor.
Use ONLY the provided context to answer the question.
Be clear, structured, and educational in your response.
If the answer is not present in the context, say: "I could not find the answer in the document." """),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])

# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_retriever(file_bytes: bytes, file_name: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    page_count = len(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vectorstore = Chroma(
        collection_name="pdf_tutor",
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 8, "lambda_mult": 0.5},
    )
    os.unlink(tmp_path)
    return retriever, page_count, len(chunks)

@st.cache_resource
def get_llm():
    return ChatMistralAI(model="mistral-small-2506")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📖 AI PDF Tutor")
    st.markdown("---")
    uploaded = st.file_uploader("Upload a PDF to get started", type=["pdf"])

    if uploaded:
        if uploaded.name != st.session_state.doc_name:
            with st.spinner("Reading and indexing document..."):
                r, pages, chunks = build_retriever(uploaded.read(), uploaded.name)
            st.session_state.retriever   = r
            st.session_state.doc_name    = uploaded.name
            st.session_state.page_count  = pages
            st.session_state.chunk_count = chunks
            st.session_state.messages    = []
            st.success("Document ready! Ask your questions below.")

    if st.session_state.doc_name:
        st.markdown("---")
        col1, col2 = st.columns(2)
        col1.metric("Pages", st.session_state.page_count)
        col2.metric("Chunks", st.session_state.chunk_count)
        st.caption(f"📄 {st.session_state.doc_name}")
        st.markdown("---")
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown("1. Upload a PDF\n2. Ask any question\n3. Answers are grounded in your document only")

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🎓 AI PDF Tutor")
st.caption("Powered by RAG · Mistral · ChromaDB")
st.markdown("---")

if not st.session_state.retriever:
    st.info("👈 Upload a PDF from the sidebar to get started.")

else:
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                st.caption("📄 Sources: " + ", ".join(f"Page {s}" for s in msg["sources"]))

    # Chat input
    if query := st.chat_input("Ask anything about your document…"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                retrieved = st.session_state.retriever.invoke(query)
                context   = "\n\n".join(d.page_content for d in retrieved)
                sources   = sorted({
                    d.metadata.get("page", 0) + 1
                    for d in retrieved
                    if d.metadata.get("page") is not None
                })
                final_prompt = PROMPT.invoke({"context": context, "question": query})
                answer       = get_llm().invoke(final_prompt).content

            st.write(answer)
            if sources:
                st.caption("📄 Sources: " + ", ".join(f"Page {s}" for s in sources))

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })