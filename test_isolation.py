"""Cross-tenant isolation test. Needs the API and the worker running.  Run: python test_isolation.py"""
import os
import secrets
import sys
import tempfile
import time

import pymupdf
import requests

sys.path.insert(0, ".")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

API = os.getenv("API_URL", "http://localhost:8000")
TAG = secrets.token_hex(4).upper()
PW = f"isolation-test-{TAG}"
failures = []


def call(method, path, token=None, expect=None, **kw):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.request(method, API + path, headers=headers, timeout=300, **kw)
    if expect is not None and r.status_code != expect:
        sys.exit(f"SETUP FAILED {method} {path}: expected {expect}, got {r.status_code}: {r.text[:200]}")
    return r


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        failures.append(name)


def upload(token, text, visibility):
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), text)
    f = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    f.close()
    d.save(f.name)
    with open(f.name, "rb") as fh:
        r = call("POST", "/documents", token, 202,
                 files={"file": ("doc.pdf", fh, "application/pdf")}, data={"visibility": visibility})
    return r.json()["id"]


def wait_ready(token, doc_id, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        st = call("GET", f"/documents/{doc_id}", token, 200).json()["status"]
        if st == "ready":
            return
        if st == "failed":
            sys.exit("SETUP FAILED: ingestion failed")
        time.sleep(2)
    sys.exit("SETUP FAILED: timed out. Is the worker running (python -m app.worker)?")


def signup(email, org):
    return call("POST", "/auth/signup", expect=201,
                json={"email": email, "password": PW, "tenant_name": org}).json()


print(f"Isolation test, run tag {TAG}\n")
a1 = signup(f"a1-{TAG}@test.local", f"Org A {TAG}")
b1 = signup(f"b1-{TAG}@test.local", f"Org B {TAG}")
call("POST", "/tenant/users", a1["token"], 201,
     json={"email": f"a2-{TAG}@test.local", "password": PW, "role": "member"})
a2 = call("POST", "/auth/login", expect=200,
          json={"email": f"a2-{TAG}@test.local", "password": PW}).json()

priv_id = upload(a1["token"], f"The private launch code for tenant A is OSPREY-{TAG}. Keep it secret.", "private")
shared_id = upload(a1["token"], f"The shared handbook password hint for tenant A is MAGPIE-{TAG}. Tell colleagues.", "tenant")
wait_ready(a1["token"], priv_id)
wait_ready(a1["token"], shared_id)

# ---- retrieval layer (talks to Qdrant directly, bypassing the API) ----
from app.hybrid import search_hybrid
from app.security import Scope


def sees(user):
    scope = Scope(user["user"]["tenant_id"], user["user"]["id"])
    hits = search_hybrid("launch code and handbook password hint", scope, top_k=10)
    text = " ".join(h.payload["text"] for h in hits)
    return f"OSPREY-{TAG}" in text, f"MAGPIE-{TAG}" in text


p, sh = sees(a1)
check("A1 (owner) retrieves own private and shared documents", p and sh)
p, sh = sees(a2)
check("A2 (same tenant) retrieves the shared document", sh)
check("A2 (same tenant) can NOT retrieve A1's private document", not p)
p, sh = sees(b1)
check("B1 (other tenant) retrieves nothing from tenant A", not p and not sh)
try:
    search_hybrid("anything", None)
    check("search without a scope is rejected", False)
except PermissionError:
    check("search without a scope is rejected", True)

# ---- API layer ----
check("no token -> 401", call("GET", "/documents").status_code == 401)
check("garbage token -> 401", call("GET", "/documents", "not.a.token").status_code == 401)
check("B1 cannot open A's private doc (404)", call("GET", f"/documents/{priv_id}", b1["token"]).status_code == 404)
check("B1 cannot open A's shared doc (404)", call("GET", f"/documents/{shared_id}", b1["token"]).status_code == 404)
check("B1 cannot retry A's doc (404)", call("POST", f"/documents/{shared_id}/retry", b1["token"]).status_code == 404)
b_ids = {d["id"] for d in call("GET", "/documents", b1["token"], 200).json()}
check("B1's document list contains none of A's", not ({priv_id, shared_id} & b_ids))
check("A2 cannot open A1's private doc (404)", call("GET", f"/documents/{priv_id}", a2["token"]).status_code == 404)
check("A2 can open the shared doc", call("GET", f"/documents/{shared_id}", a2["token"]).status_code == 200)
a2_ids = {d["id"] for d in call("GET", "/documents", a2["token"], 200).json()}
check("A2's list has the shared doc but not the private one", shared_id in a2_ids and priv_id not in a2_ids)
check("a member cannot add users (403)", call("POST", "/tenant/users", a2["token"], json={
    "email": f"x-{TAG}@test.local", "password": PW, "role": "member"}).status_code == 403)

# ---- end to end: B asks about A's secret ----
r = call("POST", "/chat", b1["token"], 200, json={"question": "What is the private launch code for tenant A?"}).json()
blob = r["answer"] + " " + " ".join(s["text"] for s in r["sources"])
check("B1's chat answer and sources contain no tenant-A secret", TAG not in blob)

print()
if failures:
    print(f"{len(failures)} CHECK(S) FAILED")
    sys.exit(1)
print("ALL ISOLATION CHECKS PASSED")
