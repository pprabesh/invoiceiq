"""Score saved extractions against the answer keys.

    uv run python eval/run_eval.py --model haiku --split dev          # score outputs/haiku/
    uv run python eval/run_eval.py --model haiku sonnet --extract     # extract missing, compare
    uv run python eval/run_eval.py --split hard --extract             # the hard invoices

Writes, per model and split:
    eval/results/<model>_<split>.json   all metrics
    eval/results/<model>_<split>_errors.csv   every wrong field, for reading
    eval/results/summary_<split>.md     comparison table across the models scored

Nothing here asks a model to grade itself: correctness comes only from the labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from invoiceiq.extract import MODELS, OUTPUT_DIR, Extraction, extract_invoice  # noqa: E402
from invoiceiq.schema import SCALAR_FIELDS, Invoice  # noqa: E402
from invoiceiq.scoring import DocScore, score_invoice  # noqa: E402
from invoiceiq.validate import check_invoice, needs_review  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def extract_missing(alias: str, ids: list[str], workers: int) -> None:
    out = OUTPUT_DIR / alias
    out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (out / f"{i}.json").exists()]
    if not todo:
        return
    print(f"[{alias}] extracting {len(todo)} invoices...")

    def run(doc_id: str) -> None:
        try:
            ex = extract_invoice(ROOT / "data" / "pdfs" / f"{doc_id}.pdf", model=alias)
            (out / f"{doc_id}.json").write_text(json.dumps(ex.to_json(), indent=2) + "\n")
        except Exception as e:  # scored as missing
            print(f"  {doc_id}: FAILED {e}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, todo))


def evaluate(alias: str, entries: list[dict]) -> dict:
    out = OUTPUT_DIR / alias
    scores: list[DocScore] = []
    rows: list[dict] = []
    conf_hits: dict[str, list[bool]] = defaultdict(list)
    costs, secs, missing = [], [], []

    for entry in entries:
        doc_id = entry["id"]
        path = out / f"{doc_id}.json"
        if not path.exists():
            missing.append(doc_id)
            continue
        ex = Extraction.from_json(json.loads(path.read_text()))
        label = Invoice.model_validate_json(
            (ROOT / "data" / "labels" / f"{doc_id}.json").read_text()
        )
        s = score_invoice(doc_id, label, ex.result.invoice)
        scores.append(s)
        costs.append(ex.cost_usd)
        secs.append(ex.seconds)

        conf = {n.field: n.confidence for n in ex.result.field_notes}
        for name, ok in s.fields.items():
            conf_hits[conf.get(name, "missing")].append(ok)
        items_ok = s.items.f1 == 1.0 and s.items.exact == s.items.expected
        conf_hits[conf.get("line_items", "missing")].append(items_ok)

        review = needs_review(ex.result, check_invoice(ex.result.invoice))
        rows.append(
            {
                "doc_id": doc_id,
                "scanned": entry["scanned"],
                "layout": entry["layout"],
                "traps": entry.get("traps", []),
                "all_correct": s.all_correct,
                "field_acc": mean(s.fields.values()),
                "needs_review": review,
                "errors": [
                    {"field": f, "expected": e, "got": g, "confidence": conf.get(f, "missing")}
                    for f, e, g in s.errors
                ],
            }
        )

    n = len(scores)
    auto = [r for r in rows if not r["needs_review"]]
    wrong = [r for r in rows if not r["all_correct"]]
    item_exp = sum(s.items.expected for s in scores)
    item_pred = sum(s.items.predicted for s in scores)
    item_match = sum(s.items.matched for s in scores)

    def group(pred) -> dict:
        sel = [r for r in rows if pred(r)]
        return {
            "n": len(sel),
            "field_accuracy": mean(r["field_acc"] for r in sel) if sel else None,
            "invoices_fully_correct": _rate(sum(r["all_correct"] for r in sel), len(sel)),
        }

    return {
        "model": MODELS.get(alias, alias),
        "n_scored": n,
        "missing": missing,
        "field_accuracy": mean(r["field_acc"] for r in rows) if rows else None,
        "per_field": {f: _rate(sum(s.fields[f] for s in scores), n) for f in SCALAR_FIELDS},
        "line_items": {
            "precision": _rate(item_match, item_pred),
            "recall": _rate(item_match, item_exp),
            "exact": _rate(sum(s.items.exact for s in scores), item_exp),
        },
        "invoices_fully_correct": _rate(n - len(wrong), n),
        "review": {
            "auto_approved": len(auto),
            "auto_approve_rate": _rate(len(auto), n),
            # The number that matters to AP: of the invoices we let through, how many were wrong?
            "auto_approved_with_errors": sum(not r["all_correct"] for r in auto),
            "errors_caught_by_review": _rate(sum(r["needs_review"] for r in wrong), len(wrong)),
        },
        "confidence_calibration": {
            level: {"fields": len(hits), "accuracy": mean(hits)}
            for level, hits in sorted(conf_hits.items())
        },
        "by_trap": {
            t: group(lambda r, t=t: t in r["traps"])
            for t in sorted({t for r in rows for t in r["traps"]})
        },
        "digital": group(lambda r: not r["scanned"]),
        "scanned": group(lambda r: r["scanned"]),
        "cost_per_invoice_usd": mean(costs) if costs else None,
        "seconds_per_invoice": mean(secs) if secs else None,
        "total_cost_usd": sum(costs),
        "docs": rows,
    }


def write_outputs(alias: str, split: str, m: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{alias}_{split}.json").write_text(json.dumps(m, indent=2, default=str) + "\n")
    with open(RESULTS / f"{alias}_{split}_errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "doc_id",
                "scanned",
                "traps",
                "field",
                "expected",
                "got",
                "confidence",
                "sent_to_review",
            ]  # fmt: skip
        )
        for r in m["docs"]:
            for e in r["errors"]:
                w.writerow([r["doc_id"], r["scanned"], " ".join(r["traps"]), e["field"],
                            e["expected"], e["got"], e["confidence"],
                            r["needs_review"]])  # fmt: skip


def report(alias: str, m: dict) -> str:
    rv = m["review"]
    cal = ", ".join(
        f"{k} {_pct(v['accuracy'])} of {v['fields']}"
        for k, v in m["confidence_calibration"].items()
    )
    worst = sorted((v, f) for f, v in m["per_field"].items() if v is not None and v < 1)[:3]
    lines = [
        f"## {alias} ({m['model']}): {m['n_scored']} invoices"
        + (f", {len(m['missing'])} missing" if m["missing"] else ""),
        f"- Field accuracy: {_pct(m['field_accuracy'])} "
        f"(digital {_pct(m['digital']['field_accuracy'])}, "
        f"scanned {_pct(m['scanned']['field_accuracy'])})",
        f"- Invoices fully correct: {_pct(m['invoices_fully_correct'])}",
        f"- Line items: precision {_pct(m['line_items']['precision'])}, "
        f"recall {_pct(m['line_items']['recall'])}, exact {_pct(m['line_items']['exact'])}",
        f"- Auto-approved: {_pct(rv['auto_approve_rate'])} ({rv['auto_approved']}), "
        f"of which wrong: {rv['auto_approved_with_errors']}; "
        f"errors caught by review: {_pct(rv['errors_caught_by_review'])}",
        f"- Accuracy by confidence: {cal}",
        "- Weakest fields: " + (", ".join(f"{f} {_pct(v)}" for v, f in worst) or "none"),
        *(
            [
                "- Fully correct by trap: "
                + ", ".join(
                    f"{t} {_pct(g['invoices_fully_correct'])} of {g['n']}"
                    for t, g in m["by_trap"].items()
                )
            ]
            if m["by_trap"]
            else []
        ),
        f"- Cost ${m['cost_per_invoice_usd'] or 0:.4f} and {m['seconds_per_invoice'] or 0:.1f}s "
        f"per invoice (total ${m['total_cost_usd']:.2f})",
    ]
    return "\n".join(lines)


def summary_table(split: str, results: dict[str, dict]) -> str:
    head = (
        "| Model | Invoices | Field accuracy | Fully correct | Line-item recall | "
        "Auto-approved | Auto-approved but wrong | Cost / invoice |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    rows = [
        f"| {a} | {m['n_scored']} | {_pct(m['field_accuracy'])} | "
        f"{_pct(m['invoices_fully_correct'])} | {_pct(m['line_items']['recall'])} | "
        f"{_pct(m['review']['auto_approve_rate'])} | {m['review']['auto_approved_with_errors']} | "
        f"${m['cost_per_invoice_usd'] or 0:.4f} |"
        for a, m in results.items()
    ]
    return f"### Extraction results ({split} set)\n\n" + "\n".join([head, *rows]) + "\n"


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Score extractions against the labels")
    parser.add_argument("--model", nargs="+", default=["haiku"], help="haiku, sonnet, opus")
    parser.add_argument("--split", choices=["dev", "test", "hard", "all"], default="test")
    parser.add_argument("--extract", action="store_true", help="call the API for missing outputs")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    entries = [e for e in manifest if args.split == "all" or e["split"] == args.split]

    results = {}
    for alias in args.model:
        if args.extract:
            extract_missing(alias, [e["id"] for e in entries], args.workers)
        m = evaluate(alias, entries)
        if not m["n_scored"]:
            print(f"[{alias}] no saved outputs in {OUTPUT_DIR / alias}; run with --extract")
            continue
        write_outputs(alias, args.split, m)
        results[alias] = m
        print(report(alias, m) + "\n")

    if results:
        table = summary_table(args.split, results)
        (RESULTS / f"summary_{args.split}.md").write_text(table)
        print(table)
        print(f"Details: {RESULTS}/")


if __name__ == "__main__":
    main()
