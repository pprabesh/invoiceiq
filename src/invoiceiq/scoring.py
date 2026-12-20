"""Compare an extracted invoice with its answer key, field by field.

Each field type has its own idea of "correct":
- identifiers: exact match after trimming and ignoring case and spacing
- money: within 0.01
- dates and currency: exact
- names, addresses, terms: fuzzy similarity of 90/100 or more (small spacing or
  punctuation differences in an address should not count as wrong)
- optional fields: if the answer key says null, the model must say null too, so a
  made-up PO number counts as an error
- line items: matched one-to-one by description and amount, scored as precision and recall
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from invoiceiq.schema import SCALAR_FIELDS, Invoice, LineItem

ID_FIELDS = {"invoice_number", "po_number", "vendor_tax_id"}
MONEY_FIELDS = {"subtotal", "discount", "shipping", "tax", "total"}
DATE_FIELDS = {"invoice_date", "due_date"}
TEXT_FIELDS = {"vendor_name", "vendor_address", "bill_to_name", "bill_to_address", "payment_terms"}
EXACT_FIELDS = {"currency"}
assert ID_FIELDS | MONEY_FIELDS | DATE_FIELDS | TEXT_FIELDS | EXACT_FIELDS == set(SCALAR_FIELDS)

MONEY_TOL = 0.01
TEXT_THRESHOLD = 90  # rapidfuzz ratio, 0-100
ITEM_DESC_THRESHOLD = 80


def _norm_text(s: str) -> str:
    s = s.casefold().replace("\n", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_id(s: str) -> str:
    return re.sub(r"\s+", "", s).casefold()


def field_correct(name: str, expected, actual) -> bool:
    """Is `actual` an acceptable answer for field `name`, given the label `expected`?"""
    if name in ("discount", "shipping"):  # "none" may come back as 0 or null
        expected = expected or None
        actual = actual or None
    if isinstance(actual, str) and not actual.strip():
        actual = None
    if expected is None or actual is None:
        return expected is None and actual is None
    if name in MONEY_FIELDS:
        return abs(float(expected) - float(actual)) <= MONEY_TOL
    if name in ID_FIELDS:
        return _norm_id(str(expected)) == _norm_id(str(actual))
    if name in TEXT_FIELDS:
        return fuzz.ratio(_norm_text(str(expected)), _norm_text(str(actual))) >= TEXT_THRESHOLD
    if name in DATE_FIELDS:
        return str(expected) == str(actual)
    return str(expected).strip().upper() == str(actual).strip().upper()


def _item_match(exp: LineItem, got: LineItem) -> bool:
    desc_ok = fuzz.ratio(_norm_text(exp.description), _norm_text(got.description))
    return desc_ok >= ITEM_DESC_THRESHOLD and abs(exp.amount - got.amount) <= MONEY_TOL


@dataclass
class ItemScore:
    expected: int
    predicted: int
    matched: int
    exact: int  # matched and quantity + unit price also right

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else float(self.expected == 0)

    @property
    def recall(self) -> float:
        return self.matched / self.expected if self.expected else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_items(expected: list[LineItem], predicted: list[LineItem]) -> ItemScore:
    """Greedy one-to-one matching in document order."""
    unused = list(range(len(predicted)))
    matched = exact = 0
    for exp in expected:
        for j in unused:
            if _item_match(exp, predicted[j]):
                got = predicted[j]
                matched += 1
                exact += int(
                    abs(exp.quantity - got.quantity) <= 1e-6
                    and abs(exp.unit_price - got.unit_price) <= MONEY_TOL
                )
                unused.remove(j)
                break
    return ItemScore(len(expected), len(predicted), matched, exact)


@dataclass
class DocScore:
    doc_id: str
    fields: dict[str, bool]
    items: ItemScore
    errors: list[tuple[str, object, object]] = field(default_factory=list)  # field, exp, got

    @property
    def all_correct(self) -> bool:
        return (
            all(self.fields.values())
            and self.items.f1 == 1.0
            and self.items.exact == (self.items.expected)
        )


def score_invoice(doc_id: str, expected: Invoice, predicted: Invoice) -> DocScore:
    exp = expected.model_dump(mode="json")
    got = predicted.model_dump(mode="json")
    fields, errors = {}, []
    for name in SCALAR_FIELDS:
        ok = field_correct(name, exp[name], got[name])
        fields[name] = ok
        if not ok:
            errors.append((name, exp[name], got[name]))
    items = score_items(expected.line_items, predicted.line_items)
    if items.f1 < 1.0 or items.exact < items.expected:
        errors.append(
            (
                "line_items",
                f"{items.expected} items",
                f"{items.predicted} items, {items.matched} matched, {items.exact} exact",
            )
        )
    return DocScore(doc_id, fields, items, errors)
