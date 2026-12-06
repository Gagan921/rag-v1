import os
from pathlib import Path

import streamlit as st

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from app.generate import answer
from app.ingest import ingest_pdf

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="RAG V1", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed" not in st.session_state:
    st.session_state.indexed = []

# ---------- Sidebar: upload + ingestion ----------
with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded = st.file_uploader("PDF file", type=["pdf"])

    if uploaded is not None and st.button("Process document", type="primary"):
        save_path = DATA_DIR / uploaded.name
        with st.status("Processing document...", expanded=True) as status:
            st.write("Status: uploaded")
            save_path.write_bytes(uploaded.getbuffer())
            st.write("Status: parsing, chunking, embedding and indexing (this can take a minute)")
            try:
                n = ingest_pdf(str(save_path))
            except Exception as e:  # noqa: BLE001
                status.update(label="Failed", state="error")
                st.error(f"Ingestion failed: {e}")
            else:
                if n == 0:
                    status.update(label="No text found", state="error")
                    st.warning("No text found. This may be a scanned PDF.")
                else:
                    status.update(label=f"Ready: {n} chunks indexed", state="complete")
                    st.session_state.indexed.append(uploaded.name)

    if st.session_state.indexed:
        st.subheader("Indexed this session")
        for name in st.session_state.indexed:
            st.write(f"✅ {name}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat ----------
st.header("2. Ask questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(msg["sources"], start=1):
                    st.markdown(f"**[{i}] {s['filename']}, page {s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

question = st.chat_input("Ask something about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                text, hits = answer(question)
            except Exception as e:  # noqa: BLE001
                text, hits = f"Something went wrong: {e}", []
        st.markdown(text)
        sources = [
            {
                "filename": h.payload["filename"],
                "page": h.payload["page"],
                "score": h.score,
                "text": h.payload["text"],
            }
            for h in hits
        ]
        if sources:
            with st.expander("Sources"):
                for i, s in enumerate(sources, start=1):
                    st.markdown(f"**[{i}] {s['filename']}, page {s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources}
    )
