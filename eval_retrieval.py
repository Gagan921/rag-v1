import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from app.retrievers import get_retriever
from app.security import scope_for_email

K = 5
MODE = os.getenv("MODE", "dense")
retrieve, cutoff = get_retriever(MODE, scope_for_email(os.environ.get("EVAL_EMAIL", "")))


def main(label: str):
    print(f"Retriever: {MODE} | refusal cutoff: {cutoff}")
    rows = list(csv.DictReader(open("data/eval_questions.csv", newline="")))
    results = []
    for r in rows:
        t0 = time.time()
        hits = retrieve(r["question"], K)
        latency = time.time() - t0
        pages = [h.payload["page"] for h in hits]
        top_score = hits[0].score if hits else 0.0

        if r["type"].strip() == "answerable":
            expected = {int(p) for p in r["expected_pages"].split("|") if p.strip()}
            rank = next((i for i, p in enumerate(pages, start=1) if p in expected), None)
            results.append({"question": r["question"], "type": "answerable",
                            "expected": sorted(expected), "retrieved_pages": pages,
                            "rank": rank, "top_score": round(float(top_score), 3),
                            "latency_s": round(latency, 3)})
        else:
            results.append({"question": r["question"], "type": "unanswerable",
                            "refused": top_score < cutoff,
                            "top_score": round(float(top_score), 3),
                            "latency_s": round(latency, 3)})

    ans = [x for x in results if x["type"] == "answerable"]
    unans = [x for x in results if x["type"] == "unanswerable"]
    recall_at = lambda k: sum(1 for x in ans if x["rank"] and x["rank"] <= k) / len(ans)
    mrr = sum(1 / x["rank"] for x in ans if x["rank"]) / len(ans)
    refusal = sum(1 for x in unans if x["refused"]) / len(unans)
    avg_latency = sum(x["latency_s"] for x in results) / len(results)

    print(f"\n=== Retrieval eval: {label} ===")
    for x in results:
        if x["type"] == "answerable":
            mark = "OK  " if x["rank"] else "MISS"
            print(f"{mark} rank={x['rank']} expected={x['expected']} got={x['retrieved_pages']} | {x['question'][:50]}")
        else:
            mark = "OK  " if x["refused"] else "FAIL"
            print(f"{mark} refusal top_score={x['top_score']} | {x['question'][:50]}")

    summary = {"label": label, "mode": MODE, "recall@1": round(recall_at(1), 3),
               "recall@3": round(recall_at(3), 3), "recall@5": round(recall_at(5), 3),
               "mrr": round(mrr, 3), "refusal_rate": round(refusal, 3),
               "avg_search_latency_s": round(avg_latency, 3)}
    print("\nSUMMARY", json.dumps(summary, indent=2))
    out = Path("eval_results") / f"{datetime.now():%Y%m%d_%H%M%S}_{label}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else MODE)
