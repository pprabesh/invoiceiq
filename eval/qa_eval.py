"""Score the Q&A step against answers computed from the answer keys.

    uv run python eval/qa_eval.py                # Haiku, questions about invoices in invoiceiq.db
    uv run python eval/qa_eval.py --model sonnet

Questions are generated from the labels of whatever invoices are in the database (run
`make pipeline` first), so the expected answers are exact. A number counts as correct if it
appears in the answer within 0.01; text answers must contain the expected words.
No model judges the answers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

from invoiceiq import store  # noqa: E402
from invoiceiq.qa import ask, build_index  # noqa: E402
from invoiceiq.schema import Invoice  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def _numbers(text: str) -> list[float]:
    """Numbers in an answer, accepting 1,234.56 and 1.234,56 styles."""
    out = []
    for raw in re.findall(r"\d[\d.,]*", text):
        raw = raw.rstrip(".,")
        candidates = {raw.replace(",", "")}
        if re.search(r",\d{2}$", raw):  # European decimal comma
            candidates.add(raw.replace(".", "").replace(",", "."))
        for c in candidates:
            try:
                out.append(float(c))
            except ValueError:
                pass
    return out


def has_number(answer: str, expected: float) -> bool:
    return any(abs(n - expected) <= 0.01 for n in _numbers(answer))


def has_text(answer: str, expected: str) -> bool:
    return fuzz.partial_ratio(expected.casefold(), answer.casefold()) >= 90


def has_date(answer: str, d: date) -> bool:
    forms = {d.isoformat(), d.strftime("%B %-d, %Y"), d.strftime("%-d %B %Y"),
             d.strftime("%b %-d, %Y"), d.strftime("%-d %b %Y")}  # fmt: skip
    return any(f.casefold() in answer.casefold() for f in forms)


def build_questions(labels: dict[str, Invoice]) -> list[dict]:
    ids = sorted(labels)
    qs: list[dict] = []

    def q(question, kind, expected, source):
        qs.append({"question": question, "kind": kind, "expected": expected, "source": source})

    for doc_id in ids[:3]:
        inv = labels[doc_id]
        q(f"What is the total amount due on invoice {inv.invoice_number}?", "number",
          inv.total, "sql")  # fmt: skip
        q(f"Which company issued invoice {inv.invoice_number}?", "text", inv.vendor_name, "sql")
    with_due = [i for i in ids if labels[i].due_date][:2]
    for doc_id in with_due:
        inv = labels[doc_id]
        q(f"When is invoice {inv.invoice_number} due?", "date", inv.due_date.isoformat(), "sql")
    with_terms = [i for i in ids if labels[i].payment_terms][:2]
    for doc_id in with_terms:
        inv = labels[doc_id]
        q(f"What are the payment terms on the invoice from {inv.vendor_name}?", "text",
          inv.payment_terms, "search")  # fmt: skip

    q("How many invoices are there in total?", "number", len(ids), "sql")
    q("How many invoices include a discount?", "number",
      sum(labels[i].discount is not None for i in ids), "sql")  # fmt: skip
    for cur in sorted({labels[i].currency for i in ids}):
        total = round(sum(labels[i].total for i in ids if labels[i].currency == cur), 2)
        q(f"What is the combined total of all {cur} invoices?", "number", total, "sql")
    usd = [i for i in ids if labels[i].currency == "USD"]
    if usd:
        top = max(usd, key=lambda i: labels[i].total)
        q("Which vendor has the largest single invoice total in USD?", "text",
          labels[top].vendor_name, "sql")  # fmt: skip
    return qs


def check(kind: str, answer: str, expected) -> bool:
    if kind == "number":
        return has_number(answer, float(expected))
    if kind == "date":
        return has_date(answer, date.fromisoformat(expected))
    return has_text(answer, str(expected))


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Score Q&A answers")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--db", type=Path, default=store.DEFAULT_DB)
    args = parser.parse_args(argv)

    conn = store.connect(args.db)
    ids = [r["doc_id"] for r in store.list_invoices(conn)]
    if not ids:
        sys.exit("The database is empty. Run `make pipeline` first.")
    labels = {
        i: Invoice.model_validate_json((ROOT / "data" / "labels" / f"{i}.json").read_text())
        for i in ids
        if (ROOT / "data" / "labels" / f"{i}.json").exists()
    }
    index = build_index(conn)
    results, cost = [], 0.0
    for item in build_questions(labels):
        ans = ask(item["question"], args.db, model=args.model, index=index)
        ok = check(item["kind"], ans.text, item["expected"])
        cost += ans.cost_usd
        tools = [name for name, _ in ans.tool_calls]
        results.append({**item, "answer": ans.text, "correct": ok, "tools": tools,
                        "cost_usd": ans.cost_usd})  # fmt: skip
        print(f"{'OK  ' if ok else 'MISS'} {item['question']}\n     -> {ans.text[:160]!r}"
              f"  [{', '.join(tools) or 'no tools'}]")  # fmt: skip

    n_ok = sum(r["correct"] for r in results)
    summary = {
        "model": args.model,
        "questions": len(results),
        "correct": n_ok,
        "accuracy": n_ok / len(results),
        "cost_usd": cost,
        "results": results,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"qa_{args.model}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nQ&A: {n_ok}/{len(results)} correct ({n_ok / len(results):.0%}), ${cost:.3f} total")


if __name__ == "__main__":
    main()
