# InvoiceIQ

Invoice extraction with Claude. InvoiceIQ reads vendor invoice PDFs and pulls out structured
fields: number, dates, vendor, line items and totals. Plain business rules check the result,
and anything risky goes to an accounts-payable (AP) clerk for review. You can ask questions
across all invoices, and an evaluation harness measures accuracy against answer keys.

**Results so far** (Claude Haiku 5.5, run on a laptop):

| Invoice set | Invoices | Field accuracy | Fully correct | Line items (recall) | Auto-approved | Auto-approved but wrong | Cost / invoice |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev (standard layouts) | 10 | 100% | 100% | 100% | 90% | 0 | $0.0013 |
| hard (2-3 traps each) | 15 | 100% | 100% | 100% | 27% | 0 | $0.0013 |

The traps in the hard set: shipping, a deposit and balance due, two tax lines, a credit line,
"$" meaning AUD, a table without headings, extra dates, a RECEIVED stamp, and messy scans.
All 25 invoices were read correctly, at about a tenth of a cent each. Two honest caveats:

- **The data is synthetic.** A perfect score on invoices I generated says the pipeline works
  end to end. It does not prove the pipeline handles any real invoice. The next test is real
  scanned invoices.
- **Routing is too cautious on hard invoices.** Only 27% were auto-approved, although all were
  correct, because Claude marked 26 fields "medium" confidence and every one of them was right.
  Routing only "low" confidence to review would approve far more. I would want a bigger,
  realistic sample before loosening it, because an auto-approved mistake costs real money.

## How it works

```mermaid
flowchart LR
    PDF[Invoice PDF] -->|PDF + instructions + schema| C[Claude Haiku 5.5<br/>extract.py]
    C -->|JSON: fields + confidence| R[Business rules<br/>validate.py]
    R -->|status + issues| DB[(SQLite<br/>store.py)]
    DB --> UI[Review screen<br/>app/review.py]
    UI -->|corrections + approve| DB
    DB --> QA[Q&A agent<br/>qa.py]
    C -. saved JSON .-> EV[Eval harness<br/>run_eval.py]
    K[Answer keys<br/>data/labels] -.-> EV
```

1. **Extract.** The PDF goes to Claude with the instructions and a schema, a list of the
   fields to fill in. Claude returns JSON with every field, plus a confidence level and a page
   number for each one. Scanned pages work too, because Claude sees an image of each page.
2. **Validate.** Plain Python checks the invoice's own arithmetic and dates. One example rule:
   subtotal − discount + shipping + tax must equal the total.
3. **Store.** The result goes into SQLite with a status: `auto_approved` or `needs_review`.
   An invoice needs review if a rule fails or Claude was unsure about any field.
4. **Review.** A Streamlit page shows the PDF next to the fields. The clerk fixes, approves and
   exports to CSV. Every change is logged.
5. **Ask.** Claude answers questions across all invoices with three tools: read-only SQL for
   numbers, keyword search over the pages for wording, and a duplicate check.
6. **Evaluate.** On the sample invoices, which have answer keys, every field is compared with
   the key. The eval reports accuracy, cost, and how many auto-approved invoices were wrong.

What Claude receives for one invoice, and what it returns (shortened):

```python
client.beta.messages.parse(
    model="claude-haiku-5-5",
    system=[{"type": "text", "text": "You extract data from vendor invoices...",
             "cache_control": {"type": "ephemeral"}}],          # cached: same for every invoice
    messages=[{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                        "data": "JVBERi0xLjQK..."}},
        {"type": "text", "text": "Extract the invoice in this PDF."}]}],
    output_config={"effort": "medium"},
    output_format=ExtractionResult,                             # the Pydantic schema
)
```

```json
{
  "invoice": {
    "invoice_number": "INV-14181", "invoice_date": "2026-11-07", "due_date": "2026-12-07",
    "po_number": "PO-77882", "vendor_name": "Jones, Black and Snow", "currency": "USD",
    "line_items": [{"description": "Support retainer", "quantity": 20, "unit_price": 864.18,
                    "amount": 17283.6}, "..."],
    "subtotal": 28766.34, "discount": null, "shipping": 149.23, "tax": 2229.4,
    "total": 31144.97, "payment_terms": "Net 30"
  },
  "field_notes": [{"field": "total", "confidence": "high", "page": 1, "note": null}, "..."]
}
```

That invoice (`hard_013`) prints "Invoice total $31,144.97", then "Less deposit received",
then "Balance due $15,572.48". The trap is to report the balance due as the total.

## Quick start

```bash
make setup                 # install dependencies with uv
ant auth login             # or put ANTHROPIC_API_KEY in .env
make test                  # 230 tests, no API calls

make eval                  # extract + score the 10 dev invoices (about $0.01)
make eval SPLIT=hard       # the 15 hard invoices (about $0.02)
make eval SPLIT=test       # the 30 held-out invoices
make pipeline              # validate + store in invoiceiq.db, print the review queue
make app                   # review screen and Ask page in the browser
make qa-eval               # Q&A questions with known answers, scored by code

uv run python -m invoiceiq.qa "What is the combined total of all EUR invoices?"
uv run python eval/run_eval.py --model haiku sonnet --split test --extract   # compare models
```

## Dataset

`data/generate.py` creates synthetic invoices with exact answer keys (`data/labels/`):

- **40 standard invoices.** These come in 5 layouts with different labels and US, German and
  UK formats. They include European numbers and dates and ambiguous UK dates. Some have
  discounts or are missing a PO number or due date, 4 run over several pages, and 10 are
  image-only scans. They are split 10 **dev** (for tuning) and 30 **test** (held out).
- **15 hard invoices** (`hard_001` to `hard_015`). Each lists its traps in `data/manifest.json`,
  and the eval reports accuracy per trap.

## Review screen

![Review screen](docs/review-screen.png)

## How accuracy is measured

`eval/run_eval.py` compares every extracted field with the answer key:

- IDs must match exactly, ignoring case and spaces.
- Money must be within 0.01 and dates must match exactly.
- Names and addresses need 90% or more fuzzy similarity.
- A value for a field that is not on the invoice counts as wrong.

Line items are matched one to one and scored on precision and recall. No model grades its own
work. The Q&A eval works the same way: its questions are built from the answer keys, and code
checks the answers.

## Design choices

- **Claude reads the PDF directly** (text and page image), so there is no separate OCR step.
- **Structured output** means the reply always fits the schema, and Pydantic validates it.
- **The cheapest model by default.** Haiku 5.5 costs about $0.0013 per invoice. The eval can
  compare Sonnet and Opus on the same invoices whenever cost or accuracy needs it.
- **Two checks, two jobs.** The rules run on every invoice and decide who reviews it. The eval
  runs on labeled samples and tells us whether a change made things better or worse.
- **SQL for numbers, search for wording.** Language models are unreliable at adding long
  lists. SQL is exact, and the SQL tool is read-only.

## Roadmap

1. [x] Scaffold, invoice schema and synthetic dataset
2. [x] Extraction with Claude (structured output, confidence per field)
3. [x] Validation rules and SQLite store
4. [x] Evaluation harness
5. [x] Streamlit review screen
6. [x] Q&A across invoices with tool use
7. [x] Harder test invoices and results
8. [ ] Real invoices (for example the FATURA dataset) and tuning the review threshold on them

New terms are explained in plain language in [docs/CONCEPTS.md](docs/CONCEPTS.md).
