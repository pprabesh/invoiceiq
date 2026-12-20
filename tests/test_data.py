"""Checks that the generated dataset is internally consistent.

If these fail, the eval would be scoring Claude against wrong answers.
"""

import json
from pathlib import Path

import pymupdf
import pytest

from invoiceiq.schema import Invoice

DATA = Path(__file__).resolve().parent.parent / "data"
MANIFEST = json.loads((DATA / "manifest.json").read_text())


@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["id"])
def test_label_matches_schema_and_math(entry):
    inv = Invoice.model_validate_json((DATA / "labels" / f"{entry['id']}.json").read_text())

    for item in inv.line_items:
        assert item.amount == pytest.approx(item.quantity * item.unit_price, abs=0.01)
    assert inv.subtotal == pytest.approx(sum(i.amount for i in inv.line_items), abs=0.01)
    expected = inv.subtotal - (inv.discount or 0) + (inv.shipping or 0) + inv.tax
    assert inv.total == pytest.approx(expected, abs=0.01)
    if inv.due_date:
        assert inv.due_date >= inv.invoice_date


@pytest.mark.parametrize("entry", MANIFEST, ids=lambda e: e["id"])
def test_pdf_exists_and_scans_have_no_text_layer(entry):
    doc = pymupdf.open(DATA / "pdfs" / f"{entry['id']}.pdf")
    assert doc.page_count == entry["pages"]
    text = "".join(page.get_text() for page in doc).strip()
    if entry["scanned"]:
        assert text == "", "scanned invoices must be image-only"
    else:
        label = json.loads((DATA / "labels" / f"{entry['id']}.json").read_text())
        assert label["invoice_number"] in text


def test_split_sizes():
    splits = [e["split"] for e in MANIFEST]
    assert splits.count("dev") == 10
    assert splits.count("test") == 30
    assert splits.count("hard") == 15
    assert any(e["scanned"] and e["split"] == "dev" for e in MANIFEST)


def test_every_trap_is_covered_and_shows_in_the_label():
    hard = [e for e in MANIFEST if e["split"] == "hard"]
    counts = {}
    for e in hard:
        for t in e["traps"]:
            counts[t] = counts.get(t, 0) + 1
        inv = Invoice.model_validate_json((DATA / "labels" / f"{e['id']}.json").read_text())
        assert (inv.shipping is not None) == ("shipping" in e["traps"])
        assert any(i.amount < 0 for i in inv.line_items) == ("credit_line" in e["traps"])
        if "symbol_currency" in e["traps"]:
            assert inv.currency == "AUD"
    assert set(counts) == {
        "shipping", "deposit", "multi_tax", "credit_line", "symbol_currency",
        "no_table_header", "distractor_dates", "stamp", "messy_scan",
    }  # fmt: skip
    assert min(counts.values()) >= 3


def test_deposit_invoices_print_a_balance_due_that_is_not_the_total():
    for e in MANIFEST:
        if "deposit" not in e["traps"] or e["scanned"]:
            continue
        text = "".join(p.get_text() for p in pymupdf.open(DATA / "pdfs" / f"{e['id']}.pdf"))
        assert "Balance due" in text and "Invoice total" in text
