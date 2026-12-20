"""SQLite storage for extracted invoices, review status and corrections.

One file (invoiceiq.db) holds everything, so the review screen, the Q&A step and the eval
all read the same data. Key fields are also stored as real columns, not just inside the
JSON, so step 6 can answer questions like "total billed by each vendor" with plain SQL.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from invoiceiq.extract import Extraction
from invoiceiq.schema import ExtractionResult, Invoice
from invoiceiq.validate import Issue, check_invoice, needs_review

Status = Literal["needs_review", "auto_approved", "approved"]

DEFAULT_DB = Path(__file__).resolve().parents[2] / "invoiceiq.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS invoices (
    doc_id          TEXT PRIMARY KEY,
    status          TEXT NOT NULL,
    invoice_number  TEXT,
    vendor_name     TEXT,
    bill_to_name    TEXT,
    invoice_date    TEXT,
    due_date        TEXT,
    po_number       TEXT,
    currency        TEXT,
    subtotal        REAL,
    discount        REAL,
    shipping        REAL,
    tax             REAL,
    total           REAL,
    invoice_json    TEXT NOT NULL,
    field_notes     TEXT NOT NULL,
    issues          TEXT NOT NULL,
    model           TEXT,
    cost_usd        REAL,
    seconds         REAL,
    extracted_at    TEXT NOT NULL,
    reviewed_at     TEXT
);
CREATE TABLE IF NOT EXISTS line_items (
    doc_id      TEXT NOT NULL REFERENCES invoices(doc_id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL,
    description TEXT,
    quantity    REAL,
    unit_price  REAL,
    amount      REAL,
    PRIMARY KEY (doc_id, idx)
);
CREATE TABLE IF NOT EXISTS corrections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id       TEXT NOT NULL REFERENCES invoices(doc_id) ON DELETE CASCADE,
    field        TEXT NOT NULL,
    old_value    TEXT,
    new_value    TEXT,
    corrected_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    # A database made before step 7 has no shipping column; add it in place.
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(invoices)")}
    if "shipping" not in cols:
        conn.execute("ALTER TABLE invoices ADD COLUMN shipping REAL")
    return conn


def _write_invoice(conn: sqlite3.Connection, doc_id: str, inv: Invoice) -> None:
    conn.execute(
        """UPDATE invoices SET invoice_number=?, vendor_name=?, bill_to_name=?, invoice_date=?,
           due_date=?, po_number=?, currency=?, subtotal=?, discount=?, shipping=?, tax=?,
           total=?,
           invoice_json=? WHERE doc_id=?""",
        (
            inv.invoice_number,
            inv.vendor_name,
            inv.bill_to_name,
            inv.invoice_date.isoformat(),
            inv.due_date.isoformat() if inv.due_date else None,
            inv.po_number,
            inv.currency,
            inv.subtotal,
            inv.discount,
            inv.shipping,
            inv.tax,
            inv.total,
            inv.model_dump_json(),
            doc_id,
        ),
    )
    conn.execute("DELETE FROM line_items WHERE doc_id=?", (doc_id,))
    conn.executemany(
        "INSERT INTO line_items VALUES (?, ?, ?, ?, ?, ?)",
        [
            (doc_id, i, li.description, li.quantity, li.unit_price, li.amount)
            for i, li in enumerate(inv.line_items)
        ],
    )


def save_extraction(conn: sqlite3.Connection, ex: Extraction) -> tuple[Status, list[Issue]]:
    """Validate an extraction, store it, and return its review status and issues."""
    issues = check_invoice(ex.result.invoice)
    status: Status = "needs_review" if needs_review(ex.result, issues) else "auto_approved"
    with conn:
        conn.execute(
            """INSERT INTO invoices (doc_id, status, invoice_json, field_notes, issues, model,
               cost_usd, seconds, extracted_at) VALUES (?, ?, '{}', ?, ?, ?, ?, ?, ?)
               ON CONFLICT(doc_id) DO UPDATE SET status=excluded.status,
               field_notes=excluded.field_notes, issues=excluded.issues, model=excluded.model,
               cost_usd=excluded.cost_usd, seconds=excluded.seconds,
               extracted_at=excluded.extracted_at, reviewed_at=NULL""",
            (
                ex.doc_id,
                status,
                json.dumps([n.model_dump() for n in ex.result.field_notes]),
                json.dumps([i.to_json() for i in issues]),
                ex.model,
                ex.cost_usd,
                ex.seconds,
                _now(),
            ),
        )
        _write_invoice(conn, ex.doc_id, ex.result.invoice)
    return status, issues


def load_result(conn: sqlite3.Connection, doc_id: str) -> ExtractionResult:
    row = conn.execute(
        "SELECT invoice_json, field_notes FROM invoices WHERE doc_id=?", (doc_id,)
    ).fetchone()
    if row is None:
        raise KeyError(doc_id)
    return ExtractionResult.model_validate(
        {"invoice": json.loads(row["invoice_json"]), "field_notes": json.loads(row["field_notes"])}
    )


def list_invoices(conn: sqlite3.Connection, status: Status | None = None) -> list[sqlite3.Row]:
    sql = "SELECT * FROM invoices"
    args: tuple[Any, ...] = ()
    if status:
        sql += " WHERE status=?"
        args = (status,)
    return conn.execute(sql + " ORDER BY doc_id", args).fetchall()


def apply_corrections(
    conn: sqlite3.Connection, doc_id: str, changes: dict[str, Any], approve: bool = True
) -> list[Issue]:
    """Apply a clerk's edits, log each one, re-run the rules, and optionally approve.

    `changes` maps Invoice field names to new values (line_items as a list of dicts).
    Raises pydantic.ValidationError if an edit does not fit the schema.
    """
    current = load_result(conn, doc_id).invoice
    data = current.model_dump(mode="json")
    logged = []
    for name, new in changes.items():
        if data.get(name) != new:
            logged.append((doc_id, name, json.dumps(data.get(name)), json.dumps(new), _now()))
            data[name] = new
    updated = Invoice.model_validate(data)
    issues = check_invoice(updated)
    with conn:
        _write_invoice(conn, doc_id, updated)
        conn.executemany(
            "INSERT INTO corrections (doc_id, field, old_value, new_value, corrected_at) "
            "VALUES (?, ?, ?, ?, ?)",
            logged,
        )
        conn.execute(
            "UPDATE invoices SET issues=? WHERE doc_id=?",
            (json.dumps([i.to_json() for i in issues]), doc_id),
        )
        if approve:
            conn.execute(
                "UPDATE invoices SET status='approved', reviewed_at=? WHERE doc_id=?",
                (_now(), doc_id),
            )
    return issues
