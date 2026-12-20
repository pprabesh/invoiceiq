"""Data model for invoices.

`Invoice` is the single source of truth for the fields we care about. It is used for:
- the ground-truth labels in data/labels/*.json
- the structured output Claude must return (wrapped in `ExtractionResult`)
- the rows stored in SQLite and shown in the review screen

Money is stored as float and compared with a 0.01 tolerance in the eval. Optional fields
are required-but-nullable: Claude must return them explicitly, as `null` when the value is
not printed on the invoice; the eval counts a made-up value
for a missing field as an error.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Confidence = Literal["high", "medium", "low"]


class LineItem(BaseModel):
    description: str = Field(description="Item or service description as printed")
    quantity: float = Field(description="Quantity billed")
    unit_price: float = Field(description="Price per unit, before tax")
    amount: float = Field(description="Line total as printed (usually quantity x unit price)")


class Invoice(BaseModel):
    invoice_number: str = Field(description="Invoice identifier exactly as printed")
    invoice_date: date = Field(description="Date the invoice was issued")
    due_date: date | None = Field(description="Payment due date; null if not printed")
    po_number: str | None = Field(description="Purchase order number; null if not printed")
    vendor_name: str = Field(description="Company that issued the invoice")
    vendor_address: str = Field(description="Vendor address, lines joined with ', '")
    vendor_tax_id: str | None = Field(description="Vendor VAT / tax ID; null if not printed")
    bill_to_name: str = Field(description="Customer being billed")
    bill_to_address: str = Field(description="Bill-to address, lines joined with ', '")
    currency: str = Field(description="ISO 4217 currency code, e.g. USD, EUR, GBP")
    line_items: list[LineItem] = Field(description="Every billed line, across all pages")
    subtotal: float = Field(description="Sum of the line items, before discount, shipping and tax")
    discount: float | None = Field(description="Discount amount as a positive number; null if none")
    shipping: float | None = Field(
        description="Shipping, freight or delivery charge listed below the subtotal; null if none"
    )
    tax: float = Field(description="Total tax amount, all tax lines added up; 0 if none")
    total: float = Field(
        description="Invoice total after discount, shipping and tax, before any deposit or "
        "payment already received"
    )
    payment_terms: str | None = Field(
        description="Payment terms as printed, e.g. 'Net 30'; null if none"
    )

    @model_validator(mode="before")
    @classmethod
    def _older_files(cls, data):
        """Answer keys and saved outputs from before `shipping` existed load as no shipping."""
        if isinstance(data, dict):
            data.setdefault("shipping", None)
        return data


# Fields scored one by one in the eval (line items are scored separately).
SCALAR_FIELDS: tuple[str, ...] = tuple(f for f in Invoice.model_fields if f != "line_items")


class FieldNote(BaseModel):
    """Claude's confidence and source page for one extracted field."""

    field: str = Field(description="Name of an Invoice field, e.g. 'total'")
    confidence: Confidence
    page: int | None = Field(description="1-based page the value came from")
    note: str | None = Field(description="Why confidence is not high, if so")


class ExtractionResult(BaseModel):
    """What the extraction step returns for one PDF."""

    invoice: Invoice
    field_notes: list[FieldNote] = Field(
        description="One entry per Invoice field, including line_items"
    )
