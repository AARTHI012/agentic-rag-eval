"""Streamlit chat UI.  Run:  streamlit run app.py"""
import streamlit as st

import config
from agent import is_abstain, run_agent, run_baseline
from retrieval import Retriever

st.set_page_config(page_title="RAG Agent", page_icon="📚")
st.title("📚 Document Q&A Agent")


@st.cache_resource
def get_retriever(collection):
    return Retriever(collection)


with st.sidebar:
    st.header("Settings")
    collection = st.text_input("Collection", config.DEFAULT_COLLECTION)
    mode = st.radio("Mode", ["Agent", "Baseline (fixed RAG)"])
    k = st.slider("Passages per search (k)", 1, 10, 5)
    hybrid = st.checkbox("Hybrid search (vector + BM25)")
    rerank = st.checkbox("Cross-encoder rerank")
    st.caption(f"LLM backend: {config.LLM_BACKEND} "
               f"({config.OLLAMA_MODEL if config.LLM_BACKEND == 'ollama' else config.API_MODEL})")
    if st.button("Clear chat"):
        st.session_state.messages = []

try:
    retriever = get_retriever(collection)
except Exception as e:
    st.error(f"Could not open collection '{collection}'. Run `python ingest.py` first.\n\n{e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(msg):
    with st.expander(f"Sources ({len(msg['retrieved'])}) · searches: {msg['searches']}"):
        for r in msg["retrieved"]:
            st.markdown(f"**{r['source']}, p.{r['page']}**")
            st.caption(r["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("retrieved"):
            show_sources(m)

if prompt := st.chat_input("Ask a question about your documents"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            runner = run_agent if mode == "Agent" else run_baseline
            res = runner(prompt, retriever, history=history, k=k, hybrid=hybrid, rerank=rerank)
        st.markdown(res["answer"])
        msg = {"role": "assistant", "content": res["answer"],
               "retrieved": [] if is_abstain(res["answer"]) else res["retrieved"],
               "searches": res["searches"]}
        if msg["retrieved"]:
            show_sources(msg)
    st.session_state.messages.append(msg)
