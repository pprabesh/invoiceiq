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
    assert inv.total == pytest.approx(inv.subtotal - (inv.discount or 0) + inv.tax, abs=0.01)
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
    assert any(e["scanned"] and e["split"] == "dev" for e in MANIFEST)
