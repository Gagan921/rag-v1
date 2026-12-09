import sys

import requests

from app.hybrid import search_hybrid

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3.5:4b"
TOP_K = 5
MIN_SCORE = 0.5  # below this, treat the evidence as too weak to answer

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite the sources you use like [1] or [2] right after the claim. "
    "If the sources contain the answer, answer it fully and NEVER add a refusal sentence. "
    "Only if the sources do not contain the answer, reply with exactly: "
    "'I could not find this in the document.' and nothing else."
)


def build_context(hits):
    blocks = []
    for i, h in enumerate(hits, start=1):
        p = h.payload
        blocks.append(f"[{i}] ({p['filename']}, page {p['page']})\n{p['text']}")
    return "\n\n".join(blocks)


def answer(question: str, scope):
    hits = [h for h in search_hybrid(question, scope, top_k=TOP_K) if h.score >= MIN_SCORE]
    if not hits:
        return "I could not find this in the document.", []

    user_msg = f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"], hits


if __name__ == "__main__":
    import os

    from app.security import scope_for_email

    if len(sys.argv) < 2:
        print('Usage: EVAL_EMAIL=you@example.com python -m app.generate "your question"')
        sys.exit(1)
    text, hits = answer(" ".join(sys.argv[1:]), scope_for_email(os.environ.get("EVAL_EMAIL", "")))
    print("\nANSWER\n" + text)
    print("\nSOURCES")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] {h.payload['filename']}, page {h.payload['page']} (score {h.score:.2f})")
