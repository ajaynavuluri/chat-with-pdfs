"""Streamlit UI:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from rag.llm import LLMClient, OfflineLLMClient
from rag.pipeline import RAGPipeline
from rag.store import HybridStore

load_dotenv()
INDEX_DIR = "data/index"


def streamlit_llm_config():
    try:
        return {
            key: st.secrets.get(key)
            for key in (
                "LLM_PROVIDER",
                "PERSIST_INDEX",
                "OPENAI_API_KEY",
                "OPENAI_BASE_URL",
                "CHAT_MODEL",
                "EMBED_MODEL",
            )
        }
    except StreamlitSecretNotFoundError:
        return {}


st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
st.title("📄 Chat with your PDFs")

llm_config = streamlit_llm_config()
persist_index = str(
    llm_config.get("PERSIST_INDEX") or os.getenv("PERSIST_INDEX", "false")
).lower() in {"1", "true", "yes"}

if "pipeline" not in st.session_state:
    store = (
        HybridStore.load(INDEX_DIR)
        if persist_index and Path(INDEX_DIR, "chunks.json").exists()
        else HybridStore()
    )
    provider = (
        llm_config.pop("LLM_PROVIDER", None) or os.getenv("LLM_PROVIDER", "offline")
    ).lower()
    if provider == "offline":
        llm = OfflineLLMClient()
    elif provider in ("ollama", "openai"):
        if provider == "openai" and not (llm_config.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")):
            raise ValueError("Set OPENAI_API_KEY in the environment or Streamlit Secrets.")
        llm = LLMClient(**llm_config)
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
    st.session_state.pipeline = RAGPipeline(llm, store)
    st.session_state.messages = []
pipeline: RAGPipeline = st.session_state.pipeline

if isinstance(pipeline.llm, OfflineLLMClient):
    st.info("Free offline mode: answers are matching PDF excerpts with citations, not AI-generated summaries.")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index documents", disabled=not files):
        with st.spinner("Reading, chunking and embedding..."):
            total = sum(pipeline.ingest_pdf(f, f.name) for f in files)
            if persist_index:
                pipeline.store.save(INDEX_DIR)
        st.success(f"Indexed {total} chunks.")
    if pipeline.store.chunks:
        st.caption("Indexed: " + ", ".join(pipeline.store.sources()))
    if not persist_index:
        st.caption("Uploaded PDFs stay in this session and are not saved to shared disk.")
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve", 2, 10, 4)
    multi_query = st.toggle("Multi-query retrieval", value=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask something about your PDFs"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = pipeline.ask(question, st.session_state.messages, top_k, multi_query)
        st.markdown(answer.text)
        if answer.sources:
            with st.expander("Sources"):
                for s in answer.sources:
                    st.markdown(f"**{s['source']} - page {s['page']}**\n\n> {s['snippet']}...")
    st.session_state.messages += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": answer.text}]
