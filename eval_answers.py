import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import os

from app.generate import answer
from app.security import scope_for_email

SCOPE = scope_for_email(os.environ.get("EVAL_EMAIL", ""))

REFUSAL = "could not find this in the document"


def keywords_ok(text, spec):
    t = text.lower()
    return all(any(alt.strip() in t for alt in grp.split("|")) for grp in spec.lower().split(";") if grp.strip())


def main(label):
    rows = list(csv.DictReader(open("data/eval_questions.csv", newline="")))
    results = []
    for r in rows:
        t0 = time.time()
        text, hits = answer(r["question"], SCOPE)
        latency = time.time() - t0
        has_phrase = REFUSAL in text.lower()
        refused = has_phrase and len(text.strip()) < 120
        mixed = has_phrase and not refused
        if r["type"].strip() == "answerable":
            expected = {int(p) for p in r["expected_pages"].split("|") if p.strip()}
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
            cited_pages = {hits[n - 1].payload["page"] for n in cited if 1 <= n <= len(hits)}
            results.append({
                "question": r["question"], "type": "answerable", "refused": refused, "mixed": mixed,
                "answer_ok": (not refused) and (not mixed) and keywords_ok(text, r["expected_keywords"]),
                "citation_ok": bool(cited_pages & expected), "cited_pages": sorted(cited_pages),
                "latency_s": round(latency, 1), "answer": text,
            })
        else:
            results.append({
                "question": r["question"], "type": "unanswerable", "refused": refused, "mixed": mixed,
                "latency_s": round(latency, 1), "answer": text,
            })
        print(f"... {len(results)}/{len(rows)} done", flush=True)

    ans = [x for x in results if x["type"] == "answerable"]
    unans = [x for x in results if x["type"] == "unanswerable"]
    print(f"\n=== Answer eval: {label} ===")
    for x in ans:
        flags = f"answer={'OK' if x['answer_ok'] else 'BAD'} cite={'OK' if x['citation_ok'] else 'BAD'}"
        if x["refused"]:
            flags += " (REFUSED)"
        if x.get("mixed"):
            flags += " (MIXED)"
        print(f"{flags}  cited={x['cited_pages']} | {x['question'][:55]}")
    for x in unans:
        print(f"refusal={'OK' if x['refused'] else 'BAD'} | {x['question'][:55]}")

    summary = {
        "label": label,
        "answer_correctness": round(sum(x["answer_ok"] for x in ans) / len(ans), 3),
        "citation_correctness": round(sum(x["citation_ok"] for x in ans) / len(ans), 3),
        "wrong_refusals": sum(x["refused"] for x in ans),
        "mixed_answers": sum(x.get("mixed", False) for x in results),
        "refusal_accuracy": round(sum(x["refused"] for x in unans) / len(unans), 3),
        "avg_latency_s": round(sum(x["latency_s"] for x in results) / len(results), 1),
    }
    print("\nSUMMARY", json.dumps(summary, indent=2))
    out = Path("eval_results") / f"{datetime.now():%Y%m%d_%H%M%S}_answers_{label}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "answers")
