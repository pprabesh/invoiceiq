"""Tests for the validation rules and the SQLite store (no API calls)."""

from datetime import date
from pathlib import Path

import pydantic
import pytest

from invoiceiq import store
from invoiceiq.extract import Extraction, Usage
from invoiceiq.schema import SCALAR_FIELDS, ExtractionResult, FieldNote, Invoice
from invoiceiq.validate import check_invoice, needs_review, unsure_fields

DATA = Path(__file__).resolve().parent.parent / "data"
TODAY = date(2026, 12, 31)


def label(doc_id="inv_001") -> Invoice:
    return Invoice.model_validate_json((DATA / "labels" / f"{doc_id}.json").read_text())


def result(inv: Invoice, confidence="high", unsure=()) -> ExtractionResult:
    notes = [
        FieldNote(field=f, confidence="low" if f in unsure else confidence, page=1, note=None)
        for f in (*SCALAR_FIELDS, "line_items")
    ]
    return ExtractionResult(invoice=inv, field_notes=notes)


def rules(inv: Invoice) -> set[str]:
    return {i.rule for i in check_invoice(inv, today=TODAY)}


@pytest.mark.parametrize(
    "doc_id", [f"inv_{i:03d}" for i in range(1, 41)] + [f"hard_{i:03d}" for i in range(1, 16)]
)
def test_every_correct_label_passes(doc_id):
    assert [i for i in check_invoice(label(doc_id), today=TODAY) if i.severity == "error"] == []


def test_wrong_total_is_caught():
    inv = label().model_copy(update={"total": label().total + 10})
    assert "total_math" in rules(inv)


def test_shipping_counts_toward_the_total():
    inv = label("hard_001")  # has freight
    assert inv.shipping
    assert "total_math" not in rules(inv)
    assert "total_math" in rules(inv.model_copy(update={"shipping": None}))
    assert "shipping_positive" in rules(inv.model_copy(update={"shipping": -inv.shipping}))


def test_balance_due_read_as_total_is_caught():
    inv = label("hard_002")  # deposit paid; label total is the full invoice total
    assert "total_math" in rules(inv.model_copy(update={"total": round(inv.total * 0.7, 2)}))


def test_old_files_without_shipping_still_load():
    data = label().model_dump(mode="json")
    del data["shipping"]
    assert Invoice.model_validate(data).shipping is None


def test_old_database_gets_shipping_column(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    old = sqlite3.connect(db)
    old.executescript(store.SCHEMA.replace("    shipping        REAL,\n", ""))
    old.close()
    conn = store.connect(db)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(invoices)")}
    assert "shipping" in cols


def test_misread_line_amount_breaks_subtotal():
    inv = label()
    items = [li.model_copy() for li in inv.line_items]
    items[0] = items[0].model_copy(update={"amount": items[0].amount + 100})
    assert {"line_amount", "subtotal_matches_lines"} <= rules(
        inv.model_copy(update={"line_items": items})
    )


def test_swapped_dates_are_caught():
    inv = label("inv_002")
    if inv.due_date is None or inv.due_date == inv.invoice_date:
        pytest.skip("needs a later due date")
    swapped = inv.model_copy(update={"invoice_date": inv.due_date, "due_date": inv.invoice_date})
    assert "due_after_issue" in rules(swapped)


def test_odd_currency_is_a_warning_only():
    inv = label().model_copy(update={"currency": "XYZ"})
    issues = [i for i in check_invoice(inv, today=TODAY) if i.rule == "currency_code"]
    assert issues and issues[0].severity == "warning"


def test_review_decision():
    assert not needs_review(result(label()), check_invoice(label(), today=TODAY))
    assert needs_review(result(label(), unsure=("total",)))
    assert unsure_fields(result(label(), unsure=("po_number",))) == {"po_number": "low"}
    bad = label().model_copy(update={"total": 1.0})
    assert needs_review(result(bad))


def _ex(doc_id="inv_001", **kw) -> Extraction:
    return Extraction(
        doc_id=doc_id,
        result=result(label(doc_id), **kw),
        model="claude-haiku-5-5",
        seconds=1.0,
        usage=Usage(1000, 500),
    )


def test_store_roundtrip_and_status(tmp_path):
    conn = store.connect(tmp_path / "t.db")
    status, _ = store.save_extraction(conn, _ex())
    assert status in ("auto_approved", "needs_review")
    assert store.load_result(conn, "inv_001").invoice == label()
    n_lines = conn.execute("SELECT COUNT(*) FROM line_items").fetchone()[0]
    assert n_lines == len(label().line_items)

    status, _ = store.save_extraction(conn, _ex("inv_002", unsure=("total",)))
    assert status == "needs_review"
    assert [r["doc_id"] for r in store.list_invoices(conn, "needs_review")] == ["inv_002"]


def test_corrections_are_logged_and_approve(tmp_path):
    conn = store.connect(tmp_path / "t.db")
    store.save_extraction(conn, _ex("inv_002", unsure=("po_number",)))
    store.apply_corrections(conn, "inv_002", {"po_number": "PO-12345"})
    assert store.load_result(conn, "inv_002").invoice.po_number == "PO-12345"
    row = conn.execute("SELECT field, new_value FROM corrections").fetchone()
    assert tuple(row) == ("po_number", '"PO-12345"')
    assert store.list_invoices(conn, "approved")[0]["doc_id"] == "inv_002"


def test_bad_correction_is_rejected(tmp_path):
    conn = store.connect(tmp_path / "t.db")
    store.save_extraction(conn, _ex())
    with pytest.raises(pydantic.ValidationError):
        store.apply_corrections(conn, "inv_001", {"invoice_date": "next Tuesday"})


def test_extraction_json_roundtrip():
    ex = _ex()
    assert Extraction.from_json(ex.to_json()).result == ex.result
