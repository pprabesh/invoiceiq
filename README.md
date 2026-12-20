# InvoiceIQ

Invoice extraction with Claude. InvoiceIQ reads vendor invoice PDFs, pulls out structured fields,
flags anything uncertain for an accounts-payable clerk to review, answers questions across all
invoices, and measures its own accuracy with an evaluation harness.

> Work in progress. Built one step at a time; see the roadmap below.

## Quick start

```bash
make setup     # install dependencies with uv
make data      # regenerate the 40 sample invoices and their answer keys
make test      # check the dataset and extraction code (no API calls)

cp .env.example .env   # add your ANTHROPIC_API_KEY
make extract           # extract the 10 dev invoices with Haiku into outputs/haiku/
make extract MODEL=sonnet   # same with Sonnet, to compare
make pipeline          # validate + store in invoiceiq.db and print the review queue (reuses outputs/)

make eval                          # score Haiku on the 10 dev invoices
make eval SPLIT=test               # the 30 held-out invoices (the reported score)
uv run python eval/run_eval.py --model haiku sonnet --split test --extract   # compare models
uv run python -m invoiceiq.extract data/pdfs/inv_004.pdf   # one invoice, printed as JSON
```

## Dataset

`data/generate.py` creates 40 synthetic invoices with exact answer keys (`data/labels/`):

- 5 layouts with different labels ("Invoice #", "Ref", "Bill No."), US, German and UK formats
- European numbers and dates (`1.234,56 EUR`, `26.05.2026`) and ambiguous UK dates (`10/04/2026`)
- discounts, missing PO numbers and due dates, and 4 multi-page invoices
- 10 image-only "scans" with skew, blur and noise (no text layer, so OCR or vision is required)

`data/manifest.json` splits them into 10 **dev** invoices (used to tune prompts) and 30 **test**
invoices (held out for the reported score).

A separate **hard** split (`hard_001` to `hard_015`) adds what real invoices do: shipping
below the subtotal, a deposit with a "Balance due" line, two tax lines, negative credit lines,
a `$` that means AUD, tables without headings, distracting order and delivery dates, a
"RECEIVED" stamp, and badly scanned pages. Each invoice lists its traps in the manifest, and
the eval reports accuracy per trap:

```bash
make eval SPLIT=hard        # about $0.02 with Haiku
```

## Review screen

`make app` opens the clerk's review queue: the invoice page on the left, the extracted fields on
the right, with failed checks and low-confidence fields highlighted. Corrections are saved,
logged and the invoice approved; approved invoices export to CSV.

![Review screen](docs/review-screen.png)

## Ask questions across invoices

```bash
uv run python -m invoiceiq.qa "What is the combined total of all EUR invoices?"
make qa-eval     # questions with known answers, scored automatically
```

Claude gets three tools and picks which to call: read-only SQL over the extracted data (for
anything with numbers), keyword search over the invoice pages (for wording), and a duplicate
check. The **Ask** page in `make app` does the same in the browser and shows the SQL it ran.

## How accuracy is measured

`eval/run_eval.py` compares every extracted field with the answer key. IDs must match exactly
(ignoring case and spaces), money within 0.01, dates exactly, names and addresses with 90%+
fuzzy similarity, and a value for a field that is not on the invoice counts as wrong. Line items
are matched one-to-one and scored on precision and recall. It also reports how many invoices
would be auto-approved and, most importantly, how many of those were wrong.

## Roadmap

1. [x] Scaffold, invoice schema and synthetic dataset
2. [x] Extraction with Claude (structured output, confidence per field)
3. [x] Validation rules and SQLite store
4. [x] Evaluation harness
5. [x] Streamlit review screen
6. [x] Q&A across invoices with citations
7. [ ] Harder test invoices (done), then results, demo and write-up

New terms are explained in plain language in [docs/CONCEPTS.md](docs/CONCEPTS.md).
