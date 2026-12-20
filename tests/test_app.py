"""Runs the Streamlit review screen headlessly with AppTest against a temporary database."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from invoiceiq import store
from invoiceiq.extract import Extraction, Usage
from invoiceiq.schema import ExtractionResult, FieldNote, Invoice

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app" / "review.py")


def _seed(db: Path) -> None:
    conn = store.connect(db)
    for doc_id, unsure in [("inv_001", ()), ("inv_003", ("po_number", "total"))]:
        inv = Invoice.model_validate_json((ROOT / "data/labels" / f"{doc_id}.json").read_text())
        notes = [
            FieldNote(field=f, confidence="low" if f in unsure else "high", page=1, note="blurry")
            for f in (*Invoice.model_fields,)
        ]
        ex = Extraction(doc_id, ExtractionResult(invoice=inv, field_notes=notes),
                        "claude-haiku-5-5", 3.0, Usage(3000, 1000))  # fmt: skip
        store.save_extraction(conn, ex)


@pytest.fixture
def app(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    _seed(db)
    monkeypatch.setenv("INVOICEIQ_DB", str(db))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at, db


def test_queue_shows_the_unsure_invoice(app):
    at, _ = app
    assert [o.split(" · ")[0] for o in at.sidebar.radio(key="doc").options] == ["inv_003"]
    assert at.sidebar.radio(key="doc").value == "inv_003"
    assert any("Claude was unsure about" in i.value for i in at.info)
    assert "⚠ low confidence" in at.number_input(key="inv_003_total").label


def test_correct_and_approve(app):
    at, db = app
    at.text_input(key="inv_003_po_number").set_value("PO-99999")
    submit = next(b for b in at.button if b.label == "Save corrections and approve")
    submit.click()
    at.run()
    assert not at.exception, at.exception

    conn = store.connect(db)
    row = conn.execute("SELECT status, po_number FROM invoices WHERE doc_id='inv_003'").fetchone()
    assert tuple(row) == ("approved", "PO-99999")
    logged = conn.execute("SELECT field FROM corrections WHERE doc_id='inv_003'").fetchall()
    assert [r[0] for r in logged] == ["po_number"]


def test_auto_approved_filter_and_export(app):
    at, _ = app
    at.sidebar.radio(key="status_filter").set_value("auto_approved").run()
    assert not at.exception
    assert at.sidebar.radio(key="doc").value == "inv_001"
    assert any("All checks passed" in s.value for s in at.success)


def test_ask_page_renders(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    _seed(db)
    monkeypatch.setenv("INVOICEIQ_DB", str(db))
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "ask.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Ask about your invoices"
    assert at.button[0].disabled  # nothing to ask yet
