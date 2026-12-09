import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG V1", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDFs")


def api(method, path, **kwargs):
    kwargs.setdefault("timeout", 300)
    headers = kwargs.pop("headers", {})
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    r = requests.request(method, f"{API_URL}{path}", headers=headers, **kwargs)
    if r.status_code == 401 and st.session_state.get("token"):
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        st.warning("Your session expired. Please log in again.")
        st.stop()
    r.raise_for_status()
    return r.json()


def error_text(e):
    try:
        return e.response.json().get("detail", e.response.text)
    except Exception:  # noqa: BLE001
        return str(e)


def show_sources(sources):
    with st.expander("Sources"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['filename']}, page {s['page']}** (score {s['score']:.2f})")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


try:
    requests.get(f"{API_URL}/health", timeout=5).raise_for_status()
except requests.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: uvicorn app.api:app --port 8000")
    st.stop()

# ---------- login / signup ----------
if "token" not in st.session_state:
    tab_in, tab_up = st.tabs(["Log in", "Sign up"])
    with tab_in:
        li_email = st.text_input("Email", key="li_email")
        li_pw = st.text_input("Password", type="password", key="li_pw")
        if st.button("Log in", type="primary"):
            try:
                res = api("POST", "/auth/login", json={"email": li_email, "password": li_pw})
            except requests.HTTPError as e:
                st.error(error_text(e))
            else:
                st.session_state.token, st.session_state.user = res["token"], res["user"]
                st.rerun()
    with tab_up:
        su_org = st.text_input("Organization name", key="su_org")
        su_email = st.text_input("Email", key="su_email")
        su_pw = st.text_input("Password (8+ characters)", type="password", key="su_pw")
        if st.button("Create account"):
            try:
                res = api("POST", "/auth/signup",
                          json={"email": su_email, "password": su_pw, "tenant_name": su_org})
            except requests.HTTPError as e:
                st.error(error_text(e))
            else:
                st.session_state.token, st.session_state.user = res["token"], res["user"]
                st.rerun()
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- sidebar ----------
with st.sidebar:
    u = st.session_state.user
    st.caption(f"Signed in as {u['email']} ({u['role']})")
    if st.button("Log out"):
        for k in ("token", "user", "messages"):
            st.session_state.pop(k, None)
        st.rerun()

    st.header("1. Upload a PDF")
    who = st.radio("Who can see it?", ["Only me", "Everyone in my organization"])
    visibility = "private" if who == "Only me" else "tenant"
    uploaded = st.file_uploader("PDF file", type=["pdf"])

    if uploaded is not None and st.button("Process document", type="primary"):
        try:
            doc = api("POST", "/documents",
                      files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                      data={"visibility": visibility})
        except requests.HTTPError as e:
            st.error(f"Upload failed: {error_text(e)}")
        else:
            if doc.get("duplicate"):
                st.info("You already uploaded this exact file, so nothing was reprocessed.")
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
        who_icon = "🔒" if d["visibility"] == "private" else "👥"
        st.write(f"{icons.get(d['status'], '⏳')} {who_icon} {d['filename']} ({d['status']})")
        if d["status"] == "failed" and d.get("error"):
            st.caption(d["error"])

    if st.button("Refresh list"):
        st.rerun()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- chat ----------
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
