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

## Roadmap

1. [x] Scaffold, invoice schema and synthetic dataset
2. [x] Extraction with Claude (structured output, confidence per field)
3. [x] Validation rules and SQLite store
4. [ ] Evaluation harness
5. [ ] Streamlit review screen
6. [ ] Q&A across invoices with citations
7. [ ] Results, demo and write-up

New terms are explained in plain language in [docs/CONCEPTS.md](docs/CONCEPTS.md).
