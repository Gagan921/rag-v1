import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG V1", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDFs")


def api(method, path, **kwargs):
    kwargs.setdefault("timeout", 300)
    r = requests.request(method, f"{API_URL}{path}", **kwargs)
    r.raise_for_status()
    return r.json()


def show_sources(sources):
    with st.expander("Sources"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['filename']}, page {s['page']}** (score {s['score']:.2f})")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


# Fail early with a clear message if the backend is not running
try:
    api("GET", "/health", timeout=5)
except requests.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: uvicorn app.api:app --port 8000")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar: upload, live status, document list ----------
with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded = st.file_uploader("PDF file", type=["pdf"])

    if uploaded is not None and st.button("Process document", type="primary"):
        try:
            doc = api("POST", "/documents",
                      files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")})
        except requests.HTTPError as e:
            st.error(f"Upload failed: {e.response.text}")
        else:
            if doc.get("duplicate"):
                st.info("This exact file is already indexed, so nothing was reprocessed.")
            else:
                with st.status("Processing document...", expanded=True) as box:
                    seen, deadline = None, time.time() + 600
                    while time.time() < deadline:
                        doc = api("GET", f"/documents/{doc['id']}", timeout=15)
                        if doc["status"] != seen:
                            st.write(f"Status: {doc['status']}")
                            seen = doc["status"]
                        if doc["status"] in ("ready", "failed"):
                            break
                        time.sleep(2)
                    if doc["status"] == "ready":
                        box.update(label=f"Ready: {doc['chunk_count']} chunks indexed", state="complete")
                    elif doc["status"] == "failed":
                        box.update(label="Failed", state="error")
                        st.error(doc.get("error") or "Unknown error")
                    else:
                        box.update(label="Still processing; check again shortly", state="running")

    st.subheader("Documents")
    try:
        docs = api("GET", "/documents", timeout=15)
    except requests.RequestException:
        docs = []
    icons = {"ready": "✅", "failed": "❌"}
    for d in docs:
        label = f"{icons.get(d['status'], '⏳')} {d['filename']} ({d['status']})"
        st.write(label)
        if d["status"] == "failed" and d.get("error"):
            st.caption(d["error"])

    if st.button("Refresh list"):
        st.rerun()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat ----------
st.header("2. Ask questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask something about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                result = api("POST", "/chat", json={"question": question})
                text, sources = result["answer"], result["sources"]
            except requests.RequestException as e:
                text, sources = f"Something went wrong: {e}", []
        st.markdown(text)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})
