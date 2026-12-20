"""Tests for the Q&A tools (no API calls)."""

import json
from pathlib import Path

import pytest

from invoiceiq import store
from invoiceiq.extract import Extraction, Usage
from invoiceiq.qa import UnsafeSQL, build_index, duplicates, make_tools, run_sql, search
from invoiceiq.schema import ExtractionResult, FieldNote, Invoice

ROOT = Path(__file__).resolve().parent.parent
IDS = ["inv_001", "inv_003", "inv_004", "inv_006"]  # USD digital, EUR 2-page, GBP scan, USD


def label(doc_id):
    return Invoice.model_validate_json((ROOT / "data/labels" / f"{doc_id}.json").read_text())


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    conn = store.connect(path)
    for doc_id in IDS:
        notes = [FieldNote(field=f, confidence="high", page=1, note=None)
                 for f in Invoice.model_fields]  # fmt: skip
        store.save_extraction(
            conn,
            Extraction(
                doc_id,
                ExtractionResult(invoice=label(doc_id), field_notes=notes),
                "claude-haiku-5-5",
                1.0,
                Usage(),
            ),  # fmt: skip
        )
    return path


def test_sql_sums_by_currency(db):
    out = json.loads(run_sql(db, "SELECT currency, round(sum(total), 2) FROM invoices GROUP BY 1"))
    got = dict(out["rows"])
    usd = round(sum(label(i).total for i in IDS if label(i).currency == "USD"), 2)
    assert got["USD"] == pytest.approx(usd)
    assert set(got) == {"USD", "EUR", "GBP"}


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM invoices",
        "SELECT 1; DROP TABLE invoices",
        "UPDATE invoices SET total = 0",
        "PRAGMA table_info(invoices)",
    ],
)
def test_sql_guard_rejects_writes(db, sql):
    with pytest.raises(UnsafeSQL):
        run_sql(db, sql)


def test_database_is_opened_read_only(db):
    # Even a SELECT-shaped write trick cannot change anything.
    with pytest.raises(Exception):  # noqa: B017
        run_sql(db, "WITH x AS (SELECT 1) INSERT INTO corrections VALUES (1,'a','b','c','d','e')")
    assert json.loads(run_sql(db, "SELECT count(*) FROM corrections"))["rows"] == [[0]]


def test_large_results_are_capped(db):
    out = json.loads(run_sql(db, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n "
                                 "WHERE i < 200) SELECT i FROM n"))  # fmt: skip
    assert len(out["rows"]) == 50 and "note" in out


def test_search_finds_text_and_scanned_invoices(db):
    index = build_index(store.connect(db))
    assert {p.doc_id for p in index.pages} == set(IDS)
    # inv_003 is a 2-page digital PDF: both pages indexed
    assert [p.page for p in index.pages if p.doc_id == "inv_003"] == [1, 2]
    # inv_004 is a scan: indexed from the extracted fields
    vendor = label("inv_004").vendor_name
    assert search(index, vendor, 1).startswith("[inv_004 p.1]")
    assert "No matching" in search(index, "zzzqqq", 3)


def test_duplicates(db):
    assert duplicates(db) == "No likely duplicates found."
    conn = store.connect(db)
    copy = label("inv_001")
    notes = [FieldNote(field=f, confidence="high", page=1, note=None) for f in Invoice.model_fields]
    store.save_extraction(conn, Extraction("inv_999", ExtractionResult(invoice=copy,
                          field_notes=notes), "claude-haiku-5-5", 1.0, Usage()))  # fmt: skip
    rows = json.loads(duplicates(db))["rows"]
    assert rows and rows[0][:2] == ["inv_001", "inv_999"]


def test_tools_have_schemas(db):
    tools = make_tools(db, build_index(store.connect(db)))
    names = [t.to_dict()["name"] for t in tools]
    assert names == ["query_invoices", "search_pages", "find_duplicates"]
    assert "sql" in tools[0].to_dict()["input_schema"]["required"]
    assert tools[0].call({"sql": "DELETE FROM invoices"}).startswith("SQL error")


def test_qa_eval_checks_and_questions():
    import sys

    sys.path.insert(0, str(ROOT / "eval"))
    from qa_eval import build_questions, check, has_date, has_number

    assert has_number("The total is $11,491.13.", 11491.13)
    assert has_number("Insgesamt 236.416,18 EUR", 236416.18)
    assert not has_number("about 11,000", 11491.13)
    from datetime import date

    assert has_date("It is due on May 25, 2026.", date(2026, 5, 25))
    assert has_date("due 2026-05-25", date(2026, 5, 25))
    assert check(
        "text", "The vendor is Singh, Slater and Hudson [inv_004]", "Singh, Slater and Hudson"
    )

    qs = build_questions({i: label(i) for i in IDS})
    assert len(qs) >= 10
    assert {q["source"] for q in qs} == {"sql", "search"}
    eur = next(q for q in qs if "EUR invoices" in q["question"])
    assert eur["expected"] == pytest.approx(label("inv_003").total)
