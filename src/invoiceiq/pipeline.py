"""Run the whole flow: extract -> validate -> store, and print the review queue.

    uv run python -m invoiceiq.pipeline --split dev        # reuses outputs/haiku/ if present
    uv run python -m invoiceiq.pipeline --all --model sonnet --fresh  # call the API again

Saved extractions in outputs/<model>/ are reused by default, so re-running the pipeline
(for example after changing a validation rule) costs nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from invoiceiq import store
from invoiceiq.extract import MODEL, MODELS, OUTPUT_DIR, ROOT, Extraction, extract_invoice


def _alias(model: str) -> str:
    return next((k for k, v in MODELS.items() if v == model or k == model), model)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Extract, validate and store invoices")
    parser.add_argument("--split", choices=["dev", "test", "hard"], default="dev")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model", default=_alias(MODEL))
    parser.add_argument("--fresh", action="store_true", help="ignore saved outputs, call the API")
    parser.add_argument("--db", type=Path, default=store.DEFAULT_DB)
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    ids = [m["id"] for m in manifest if args.all or m["split"] == args.split]
    out_dir = OUTPUT_DIR / _alias(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = store.connect(args.db)
    client: anthropic.Anthropic | None = None

    counts = {"auto_approved": 0, "needs_review": 0, "failed": 0}
    for doc_id in ids:
        saved = out_dir / f"{doc_id}.json"
        if saved.exists() and not args.fresh:
            ex = Extraction.from_json(json.loads(saved.read_text()))
        else:
            client = client or anthropic.Anthropic()
            try:
                ex = extract_invoice(ROOT / "data" / "pdfs" / f"{doc_id}.pdf", client, args.model)
            except Exception as e:  # keep going; report at the end
                counts["failed"] += 1
                print(f"  {doc_id}: FAILED {e}")
                continue
            saved.write_text(json.dumps(ex.to_json(), indent=2) + "\n")

        status, issues = store.save_extraction(conn, ex)
        counts[status] += 1
        errors = [i.message for i in issues if i.severity == "error"]
        flag = "review" if status == "needs_review" else "ok    "
        print(f"  {doc_id}: {flag} {'; '.join(errors)}")

    print(
        f"\n{counts['auto_approved']} auto-approved, {counts['needs_review']} need review, "
        f"{counts['failed']} failed. Database: {args.db}"
    )


if __name__ == "__main__":
    main()
