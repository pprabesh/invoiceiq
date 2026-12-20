"""Business rules that check an extracted invoice before anyone trusts it.

The model can misread a digit or a date. These plain-Python rules catch many of those
mistakes for free, because an invoice has internal arithmetic: line items add up to the
subtotal, and subtotal - discount + shipping + tax = total. A broken rule, or a field Claude was not
sure about, sends the invoice to the review queue instead of straight through.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from invoiceiq.schema import Confidence, ExtractionResult, Invoice

Severity = Literal["error", "warning"]

MONEY_TOL = 0.02  # rounding slack, in currency units
MAX_TAX_RATE = 0.30
COMMON_CURRENCIES = {
    "USD", "EUR", "GBP", "CAD", "AUD", "NZD", "CHF", "JPY", "CNY", "INR", "SEK", "NOK",
    "DKK", "PLN", "CZK", "HUF", "SGD", "HKD", "MXN", "BRL", "ZAR", "AED", "NPR",
}  # fmt: skip

# Confidence levels that send a field to human review. Tuned in step 4.
REVIEW_CONFIDENCE: frozenset[Confidence] = frozenset({"low", "medium"})


@dataclass(frozen=True)
class Issue:
    rule: str
    severity: Severity
    message: str
    fields: tuple[str, ...]

    def to_json(self) -> dict:
        return asdict(self)


def _close(a: float, b: float, tol: float = MONEY_TOL) -> bool:
    return abs(a - b) <= tol


def check_invoice(inv: Invoice, today: date | None = None) -> list[Issue]:
    """Run every rule and return the problems found (empty list = all good)."""
    today = today or date.today()
    issues: list[Issue] = []

    def add(rule: str, severity: Severity, message: str, *fields: str) -> None:
        issues.append(Issue(rule, severity, message, fields))

    # Arithmetic
    if not inv.line_items:
        add("has_line_items", "error", "No line items were extracted.", "line_items")
    else:
        for i, item in enumerate(inv.line_items, start=1):
            expected = item.quantity * item.unit_price
            if not _close(expected, item.amount):
                add(
                    "line_amount",
                    "warning",
                    f"Line {i}: {item.quantity:g} x {item.unit_price:,.2f} = {expected:,.2f}, "
                    f"but the amount is {item.amount:,.2f}.",
                    "line_items",
                )
        items_sum = sum(i.amount for i in inv.line_items)
        if not _close(items_sum, inv.subtotal, MONEY_TOL * max(1, len(inv.line_items) // 5)):
            add(
                "subtotal_matches_lines",
                "error",
                f"Line items add up to {items_sum:,.2f} but the subtotal is {inv.subtotal:,.2f}.",
                "subtotal",
                "line_items",
            )

    expected_total = inv.subtotal - (inv.discount or 0) + (inv.shipping or 0) + inv.tax
    if not _close(expected_total, inv.total):
        add(
            "total_math",
            "error",
            f"Subtotal - discount + shipping + tax = {expected_total:,.2f}, but the total is "
            f"{inv.total:,.2f}.",
            "total",
            "subtotal",
            "discount",
            "shipping",
            "tax",
        )
    if inv.total <= 0:
        add("positive_total", "error", "The total is zero or negative.", "total")
    if inv.discount is not None and inv.discount < 0:
        add("discount_positive", "error", "The discount should be a positive amount.", "discount")
    if inv.shipping is not None and inv.shipping < 0:
        add("shipping_positive", "error", "Shipping should be a positive amount.", "shipping")

    taxable = inv.subtotal - (inv.discount or 0)
    if taxable > 0 and not 0 <= inv.tax / taxable <= MAX_TAX_RATE:
        add(
            "tax_rate",
            "warning",
            f"Tax is {inv.tax / taxable:.1%} of the taxable amount, which is unusual.",
            "tax",
        )

    # Dates
    if inv.due_date and inv.due_date < inv.invoice_date:
        add("due_after_issue", "error", "The due date is before the invoice date.",
            "due_date", "invoice_date")  # fmt: skip
    if inv.invoice_date > today:
        add("not_future", "warning", "The invoice date is in the future.", "invoice_date")
    if inv.invoice_date.year < 2000:
        add("plausible_date", "error", "The invoice date is before 2000.", "invoice_date")

    # Identity and format
    if not inv.invoice_number.strip():
        add("has_number", "error", "The invoice number is empty.", "invoice_number")
    if not inv.vendor_name.strip():
        add("has_vendor", "error", "The vendor name is empty.", "vendor_name")
    if inv.currency not in COMMON_CURRENCIES:
        add("currency_code", "warning", f"'{inv.currency}' is not a common ISO currency code.",
            "currency")  # fmt: skip

    return issues


def unsure_fields(
    result: ExtractionResult, review_on: frozenset[Confidence] = REVIEW_CONFIDENCE
) -> dict[str, Confidence]:
    """Fields whose confidence is low enough to need a human look."""
    return {n.field: n.confidence for n in result.field_notes if n.confidence in review_on}


def needs_review(
    result: ExtractionResult,
    issues: list[Issue] | None = None,
    review_on: frozenset[Confidence] = REVIEW_CONFIDENCE,
) -> bool:
    """True when a person should check this invoice before it is posted."""
    issues = check_invoice(result.invoice) if issues is None else issues
    return any(i.severity == "error" for i in issues) or bool(unsure_fields(result, review_on))
