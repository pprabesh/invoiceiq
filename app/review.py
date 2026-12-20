"""InvoiceIQ review screen for an accounts-payable clerk.

    make app        # or: uv run streamlit run app/review.py

Left: the invoice page. Right: what Claude extracted, with the fields it was unsure about
and any failed business rules highlighted. The clerk fixes what is wrong and approves;
every change is logged in the corrections table. Approved invoices export to CSV.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pydantic
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from invoiceiq import store  # noqa: E402
from invoiceiq.parse import read_pages, render_page  # noqa: E402
from invoiceiq.schema import SCALAR_FIELDS, Invoice  # noqa: E402
from invoiceiq.validate import REVIEW_CONFIDENCE  # noqa: E402

DB_PATH = Path(os.environ.get("INVOICEIQ_DB", store.DEFAULT_DB))
PDF_DIR = Path(os.environ.get("INVOICEIQ_PDFS", ROOT / "data" / "pdfs"))

STATUS_LABEL = {
    "needs_review": "Needs review",
    "auto_approved": "Auto-approved",
    "approved": "Approved",
}
LABELS = {
    "invoice_number": "Invoice number",
    "invoice_date": "Invoice date",
    "due_date": "Due date",
    "po_number": "PO number",
    "vendor_name": "Vendor",
    "vendor_address": "Vendor address",
    "vendor_tax_id": "Vendor tax ID",
    "bill_to_name": "Bill to",
    "bill_to_address": "Bill-to address",
    "currency": "Currency",
    "subtotal": "Subtotal",
    "discount": "Discount",
    "shipping": "Shipping",
    "tax": "Tax",
    "total": "Total",
    "payment_terms": "Payment terms",
}
MONEY = {"subtotal", "discount", "shipping", "tax", "total"}
DATES = {"invoice_date", "due_date"}
# Fields that may be null (an empty box means "not on the invoice").
OPTIONAL = {
    f
    for f, info in Invoice.model_fields.items()
    if type(None) in getattr(info.annotation, "__args__", ())
}

st.set_page_config(page_title="InvoiceIQ review", layout="wide")


@st.cache_resource
def get_conn(path: str):
    return store.connect(path)


@st.cache_data
def page_png(pdf: str, page: int) -> bytes:
    return render_page(pdf, page)


def queue_sidebar(conn) -> str | None:
    rows = store.list_invoices(conn)
    st.sidebar.title("InvoiceIQ")
    if not rows:
        st.sidebar.info("No invoices yet. Run `make pipeline` first.")
        return None

    counts = {s: sum(r["status"] == s for r in rows) for s in STATUS_LABEL}
    st.sidebar.caption(
        " · ".join(f"{STATUS_LABEL[s]}: {n}" for s, n in counts.items())
        + f" · Claude cost: ${sum(r['cost_usd'] or 0 for r in rows):.3f}"
    )
    status = st.sidebar.radio(
        "Show",
        ["needs_review", "auto_approved", "approved", "all"],
        format_func=lambda s: STATUS_LABEL.get(s, "All"),
        key="status_filter",
    )
    shown = [r for r in rows if status == "all" or r["status"] == status]
    if not shown:
        st.sidebar.success("Nothing here. The queue is clear.")
        return None

    def label(r) -> str:
        n_err = sum(i["severity"] == "error" for i in json.loads(r["issues"]))
        flag = f" · {n_err} rule failed" if n_err else ""
        return f"{r['doc_id']} · {r['vendor_name']} · {r['currency']} {r['total']:,.2f}{flag}"

    doc_id = st.sidebar.radio(
        "Invoice", [r["doc_id"] for r in shown], format_func=lambda d: label(
            next(r for r in shown if r["doc_id"] == d)), key="doc",
    )  # fmt: skip

    approved = [r for r in rows if r["status"] in ("approved", "auto_approved")]
    st.sidebar.download_button(
        f"Export {len(approved)} approved invoices (CSV)",
        export_csv(approved),
        file_name="approved_invoices.csv",
        mime="text/csv",
        disabled=not approved,
    )
    return doc_id


def export_csv(rows) -> bytes:
    cols = ["doc_id", "status", "invoice_number", "vendor_name", "invoice_date", "due_date",
            "po_number", "currency", "subtotal", "discount", "shipping", "tax",
            "total"]  # fmt: skip
    return pd.DataFrame([{c: r[c] for c in cols} for r in rows]).to_csv(index=False).encode()


def pdf_panel(doc_id: str) -> None:
    pdf = PDF_DIR / f"{doc_id}.pdf"
    if not pdf.exists():
        st.warning(f"PDF not found: {pdf}")
        return
    pages = read_pages(pdf)
    page = 1
    if len(pages) > 1:
        page = st.radio("Page", [p.number for p in pages], horizontal=True, key=f"page_{doc_id}")
    if pages[page - 1].is_scanned:
        st.caption("Scanned page (no text layer)")
    st.image(page_png(str(pdf), page), width="stretch")


def field_input(name: str, value, note: dict | None, key: str):
    """One form input. Unsure fields get a warning marker and Claude's note."""
    unsure = note is not None and note["confidence"] in REVIEW_CONFIDENCE
    label = LABELS[name] + (f"  ⚠ {note['confidence']} confidence" if unsure else "")
    help_text = (note or {}).get("note") if unsure else None
    if name in DATES:
        return st.date_input(
            label, value=date.fromisoformat(value) if value else None, key=key, help=help_text,
            format="YYYY-MM-DD",
        )  # fmt: skip
    if name in MONEY:
        return st.number_input(
            label, value=None if value is None else float(value), step=0.01, format="%.2f",
            key=key, help=help_text,
        )  # fmt: skip
    return st.text_input(label, value=value or "", key=key, help=help_text)


def review_panel(conn, doc_id: str) -> None:
    row = conn.execute("SELECT * FROM invoices WHERE doc_id=?", (doc_id,)).fetchone()
    result = store.load_result(conn, doc_id)
    inv = result.invoice.model_dump(mode="json")
    notes = {n.field: n.model_dump() for n in result.field_notes}
    issues = json.loads(row["issues"])

    st.subheader(f"{inv['vendor_name']}: {inv['invoice_number']}")
    st.caption(
        f"{STATUS_LABEL[row['status']]} · extracted by {row['model']} in "
        f"{row['seconds'] or 0:.1f}s for ${row['cost_usd'] or 0:.4f}"
    )
    for i in issues:
        (st.error if i["severity"] == "error" else st.warning)(i["message"])
    unsure = [f for f, n in notes.items() if n["confidence"] in REVIEW_CONFIDENCE]
    if unsure:
        st.info("Claude was unsure about: " + ", ".join(LABELS.get(f, f) for f in unsure))
    if not issues and not unsure:
        st.success("All checks passed and Claude was confident about every field.")

    with st.form(key=f"form_{doc_id}"):
        values = {}
        left, right = st.columns(2)
        for i, name in enumerate(SCALAR_FIELDS):
            with left if i % 2 == 0 else right:
                values[name] = field_input(name, inv[name], notes.get(name), f"{doc_id}_{name}")

        st.markdown("**Line items**" + ("  ⚠" if "line_items" in unsure else ""))
        items = st.data_editor(
            pd.DataFrame(inv["line_items"]),
            num_rows="dynamic",
            width="stretch",
            key=f"{doc_id}_items",
        )
        save = st.form_submit_button("Save corrections and approve", type="primary")

    if save:
        changes = {}
        for name, v in values.items():
            if isinstance(v, date):
                v = v.isoformat()
            if isinstance(v, str):
                v = v.strip() or (None if name in OPTIONAL else v)
            changes[name] = v
        changes["line_items"] = items.dropna(how="all").to_dict("records")
        try:
            new_issues = store.apply_corrections(conn, doc_id, changes, approve=True)
        except pydantic.ValidationError as e:
            st.error(f"Not saved, a value doesn't fit the schema: {e.errors()[0]['msg']}")
            return
        blocking = [i for i in new_issues if i.severity == "error"]
        msg = "Saved and approved."
        if blocking:
            msg += " Note: " + " ".join(i.message for i in blocking)
        st.session_state["flash"] = msg
        st.rerun()

    history = conn.execute(
        "SELECT field, old_value, new_value, corrected_at FROM corrections WHERE doc_id=? "
        "ORDER BY id DESC",
        (doc_id,),
    ).fetchall()
    if history:
        with st.expander(f"Change history ({len(history)})"):
            st.dataframe(pd.DataFrame([dict(h) for h in history]), hide_index=True)


def main() -> None:
    conn = get_conn(str(DB_PATH))
    if msg := st.session_state.pop("flash", None):
        st.toast(msg)
    doc_id = queue_sidebar(conn)
    if doc_id is None:
        st.title("InvoiceIQ review")
        st.write("Pick an invoice in the sidebar.")
        return
    pdf_col, form_col = st.columns([5, 6], gap="large")
    with pdf_col:
        pdf_panel(doc_id)
    with form_col:
        review_panel(conn, doc_id)


main()
