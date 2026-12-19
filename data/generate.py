"""Generate synthetic invoice PDFs with exact ground-truth labels.

    uv run python data/generate.py            # 40 invoices, seed 7

Writes:
    data/pdfs/inv_XXX.pdf      the invoice (10 of them as noisy image-only "scans")
    data/labels/inv_XXX.json   ground truth in the Invoice schema
    data/manifest.json         layout, scanned flag, page count and dev/test split

The generator deliberately includes the cases that trip up extraction in real AP work:
five layouts with different labels, European number and date formats (1.234,56 and
04.03.2026), ambiguous UK dates (04/03/2026), discounts, multi-page line-item tables,
missing PO numbers and due dates, and scanned pages with skew, blur and noise.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pymupdf as fitz
from faker import Faker
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from invoiceiq.schema import Invoice, LineItem  # noqa: E402

# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    name: str
    title: str
    number_label: str
    date_label: str
    due_label: str
    po_label: str
    terms_label: str
    bill_to_label: str
    tax_label: str
    total_label: str
    date_fmt: str
    locale: str
    currency: str
    symbol: str
    euro_numbers: bool  # 1.234,56 instead of 1,234.56
    tax_rates: tuple[float, ...]
    tax_id_prefix: str | None  # always print a tax ID when set
    page: tuple[float, float]
    accent: colors.Color
    header_right: bool  # vendor block on the right, title on the left


LAYOUTS: tuple[Layout, ...] = (
    Layout(
        name="classic", title="INVOICE", number_label="Invoice #", date_label="Date",
        due_label="Due Date", po_label="P.O. #", terms_label="Terms", bill_to_label="Bill To",
        tax_label="Sales Tax", total_label="TOTAL DUE", date_fmt="%m/%d/%Y", locale="en_US",
        currency="USD", symbol="$", euro_numbers=False, tax_rates=(0.0, 0.0625, 0.08, 0.0875),
        tax_id_prefix=None, page=LETTER, accent=colors.HexColor("#1f3a5f"), header_right=False,
    ),
    Layout(
        name="modern", title="Invoice", number_label="Invoice No.", date_label="Issued",
        due_label="Payment due", po_label="Your order", terms_label="Payment terms",
        bill_to_label="Billed to", tax_label="Tax", total_label="Amount due",
        date_fmt="%B %d, %Y", locale="en_US", currency="USD", symbol="$", euro_numbers=False,
        tax_rates=(0.0, 0.07, 0.0725), tax_id_prefix=None, page=LETTER,
        accent=colors.HexColor("#6b3fa0"), header_right=True,
    ),
    Layout(
        name="euro", title="Tax Invoice", number_label="Invoice Number", date_label="Invoice date",
        due_label="Due by", po_label="PO Number", terms_label="Conditions",
        bill_to_label="Customer", tax_label="VAT 19%", total_label="Total",
        date_fmt="%d.%m.%Y", locale="de_DE", currency="EUR", symbol="EUR", euro_numbers=True,
        tax_rates=(0.19,), tax_id_prefix="DE", page=A4, accent=colors.HexColor("#0b6e4f"),
        header_right=False,
    ),
    Layout(
        name="uk", title="VAT INVOICE", number_label="Ref", date_label="Tax point",
        due_label="Pay by", po_label="Purchase order", terms_label="Terms",
        bill_to_label="Invoice to", tax_label="VAT @ 20%", total_label="Balance due",
        date_fmt="%d/%m/%Y", locale="en_GB", currency="GBP", symbol="£", euro_numbers=False,
        tax_rates=(0.20,), tax_id_prefix="GB", page=A4, accent=colors.HexColor("#8a1c1c"),
        header_right=True,
    ),
    Layout(
        name="compact", title="BILL", number_label="Bill No.", date_label="Bill date",
        due_label="Due", po_label="PO", terms_label="Terms", bill_to_label="Customer",
        tax_label="Tax", total_label="Please pay", date_fmt="%d %b %Y", locale="en_US",
        currency="USD", symbol="USD ", euro_numbers=False, tax_rates=(0.0, 0.05, 0.06),
        tax_id_prefix=None, page=LETTER, accent=colors.HexColor("#333333"), header_right=False,
    ),
)

CATALOG: tuple[tuple[str, float, float, bool], ...] = (
    # description, min price, max price, is service (fractional hours allowed)
    ("Cloud hosting - monthly plan", 49, 900, False),
    ("Software license (annual, per seat)", 120, 1500, False),
    ("Consulting services", 95, 250, True),
    ("On-site installation", 300, 2500, False),
    ("Laptop docking station", 89, 329, False),
    ("27-inch monitor", 179, 649, False),
    ("Ergonomic office chair", 199, 899, False),
    ("Printer toner cartridge", 39, 189, False),
    ("A4 copy paper, box of 5 reams", 24, 59, False),
    ("Network switch, 24-port", 189, 1200, False),
    ("Support retainer", 500, 4000, False),
    ("Data migration", 120, 220, True),
    ("Security audit", 1500, 9000, False),
    ("Training workshop (per attendee)", 150, 600, False),
    ("Courier delivery", 15, 85, False),
    ("Catering for team event", 250, 1800, False),
    ("Legal review", 180, 450, True),
    ("Translation services (per 1,000 words)", 60, 180, False),
    ("Warehouse storage (per pallet)", 18, 45, False),
    ("Freight shipping", 120, 950, False),
    ("Design services", 85, 160, True),
    ("Maintenance contract (quarterly)", 400, 3000, False),
    ("USB-C cables, pack of 10", 19, 49, False),
    ("Office cleaning service", 140, 600, False),
)

TERMS = ((14, "Net 14"), (30, "Net 30"), (45, "Net 45"), (60, "Net 60"))


# ---------------------------------------------------------------------------
# Invoice data
# ---------------------------------------------------------------------------


def _address(fake: Faker) -> str:
    return ", ".join(line.strip() for line in fake.address().splitlines() if line.strip())


def _tax_id(rng: random.Random, layout: Layout) -> str | None:
    if layout.tax_id_prefix == "DE":
        return "DE" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    if layout.tax_id_prefix == "GB":
        digits = "".join(str(rng.randint(0, 9)) for _ in range(9))
        return f"GB {digits[:3]} {digits[3:7]} {digits[7:]}"
    if rng.random() < 0.4:
        return f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"  # US EIN
    return None


def make_invoice(rng: random.Random, layout: Layout, idx: int, many_lines: bool) -> Invoice:
    fake = Faker(layout.locale)
    fake.seed_instance(rng.randint(0, 2**31))

    issued = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    due_date: date | None
    roll = rng.random()
    if roll < 0.7:
        days, terms = rng.choice(TERMS)
        due_date = issued + timedelta(days=days)
    elif roll < 0.85:
        due_date, terms = issued, "Due on receipt"
    else:
        due_date, terms = None, None  # nothing printed

    n_lines = rng.randint(28, 40) if many_lines else rng.randint(1, 8)
    items: list[LineItem] = []
    for _ in range(n_lines):
        desc, lo, hi, hourly = rng.choice(CATALOG)
        if hourly:
            qty = rng.choice([0.5, 1, 1.5, 2, 4, 6.5, 8, 12, 16])
            desc = f"{desc} (hours)"
        else:
            qty = rng.choice([1, 1, 1, 2, 3, 4, 5, 10, 12, 20])
        price = round(rng.uniform(lo, hi), 2)
        items.append(
            LineItem(description=desc, quantity=qty, unit_price=price, amount=round(qty * price, 2))
        )

    subtotal = round(sum(i.amount for i in items), 2)
    discount = round(subtotal * rng.choice([0.05, 0.1, 0.15]), 2) if rng.random() < 0.25 else None
    taxable = subtotal - (discount or 0)
    tax = round(taxable * rng.choice(layout.tax_rates), 2)
    total = round(taxable + tax, 2)

    prefix = {"classic": "INV-", "modern": "", "euro": "RE-2026-", "uk": "", "compact": "B"}
    number = {
        "classic": f"{prefix['classic']}{10000 + idx * 37}",
        "modern": f"{rng.randint(100000, 999999)}",
        "euro": f"{prefix['euro']}{idx:04d}",
        "uk": f"{rng.choice('ABCDEFGH')}{rng.choice('KLMNPQRS')}-{rng.randint(1000, 9999)}",
        "compact": f"{prefix['compact']}{rng.randint(1000, 9999)}/{issued.month:02d}",
    }[layout.name]

    return Invoice(
        invoice_number=number,
        invoice_date=issued,
        due_date=due_date,
        po_number=f"PO-{rng.randint(10000, 99999)}" if rng.random() < 0.6 else None,
        vendor_name=fake.company(),
        vendor_address=_address(fake),
        vendor_tax_id=_tax_id(rng, layout),
        bill_to_name=fake.company(),
        bill_to_address=_address(fake),
        currency=layout.currency,
        line_items=items,
        subtotal=subtotal,
        discount=discount,
        tax=tax,
        total=total,
        payment_terms=terms,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def fmt_money(x: float, layout: Layout) -> str:
    sign = "-" if x < 0 else ""
    s = f"{abs(x):,.2f}"
    if layout.euro_numbers:
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{sign}{s} {layout.symbol}"
    return f"{sign}{layout.symbol}{s}"


def fmt_qty(q: float, layout: Layout) -> str:
    s = f"{q:g}"
    return s.replace(".", ",") if layout.euro_numbers else s


def render_pdf(inv: Invoice, layout: Layout) -> bytes:
    buf = io.BytesIO()
    width, height = layout.page
    c = canvas.Canvas(buf, pagesize=layout.page)
    c.setTitle(f"{layout.title} {inv.invoice_number}")
    margin = 50
    accent = layout.accent

    def header() -> float:
        # Title and vendor block, swapped left/right by layout.
        title_x, vendor_x = (margin, width - margin) if not layout.header_right else (
            width - margin, margin)
        c.setFillColor(accent)
        c.setFont("Helvetica-Bold", 24)
        (c.drawString if title_x == margin else c.drawRightString)(title_x, height - 70,
                                                                    layout.title)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 12)
        draw = c.drawRightString if vendor_x != margin else c.drawString
        draw(vendor_x, height - 60, inv.vendor_name)
        c.setFont("Helvetica", 9)
        y = height - 74
        for part in inv.vendor_address.split(", "):
            draw(vendor_x, y, part)
            y -= 11
        if inv.vendor_tax_id:
            draw(vendor_x, y, f"Tax ID: {inv.vendor_tax_id}")
            y -= 11
        return min(y, height - 110) - 20

    y = header()

    # Bill-to on the left, invoice meta on the right.
    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(accent)
    c.drawString(margin, y, layout.bill_to_label.upper())
    c.setFillColor(colors.black)
    c.setFont("Helvetica", 9.5)
    by = y - 14
    c.drawString(margin, by, inv.bill_to_name)
    for part in inv.bill_to_address.split(", "):
        by -= 12
        c.drawString(margin, by, part)

    meta = [(layout.number_label, inv.invoice_number),
            (layout.date_label, inv.invoice_date.strftime(layout.date_fmt))]
    if inv.due_date:
        meta.append((layout.due_label, inv.due_date.strftime(layout.date_fmt)))
    if inv.po_number:
        meta.append((layout.po_label, inv.po_number))
    if inv.payment_terms:
        meta.append((layout.terms_label, inv.payment_terms))
    my = y
    for label, value in meta:
        c.setFont("Helvetica-Bold", 9.5)
        c.drawRightString(width - margin - 110, my, f"{label}:")
        c.setFont("Helvetica", 9.5)
        c.drawString(width - margin - 104, my, value)
        my -= 13

    y = min(by, my) - 30

    cols = [margin, width - margin - 230, width - margin - 150, width - margin]

    def table_header(ty: float) -> float:
        c.setFillColor(accent)
        c.rect(margin, ty - 5, width - 2 * margin, 18, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(cols[0] + 6, ty, "Description")
        c.drawRightString(cols[1], ty, "Qty")
        c.drawRightString(cols[2], ty, "Unit price")
        c.drawRightString(cols[3] - 6, ty, "Amount")
        c.setFillColor(colors.black)
        return ty - 20

    y = table_header(y)
    page_no = 1
    for i, item in enumerate(inv.line_items):
        if y < 150:
            c.setFont("Helvetica-Oblique", 8)
            c.drawRightString(width - margin, 40, f"Page {page_no} - continued on next page")
            c.showPage()
            page_no += 1
            c.setFont("Helvetica-Bold", 10)
            c.drawString(margin, height - 60, f"{layout.title} {inv.invoice_number} (continued)")
            y = table_header(height - 90)
        if i % 2 == 1:
            c.setFillColor(colors.HexColor("#f2f2f2"))
            c.rect(margin, y - 4, width - 2 * margin, 15, fill=1, stroke=0)
            c.setFillColor(colors.black)
        c.setFont("Helvetica", 9)
        c.drawString(cols[0] + 6, y, item.description)
        c.drawRightString(cols[1], y, fmt_qty(item.quantity, layout))
        c.drawRightString(cols[2], y, fmt_money(item.unit_price, layout))
        c.drawRightString(cols[3] - 6, y, fmt_money(item.amount, layout))
        y -= 15

    # Totals block.
    y -= 10
    c.setStrokeColor(accent)
    c.line(width - margin - 220, y + 8, width - margin, y + 8)
    rows = [("Subtotal", inv.subtotal)]
    if inv.discount:
        rows.append(("Discount", -inv.discount))
    rows.append((layout.tax_label, inv.tax))
    for label, value in rows:
        c.setFont("Helvetica", 9.5)
        c.drawRightString(width - margin - 110, y - 6, label)
        c.drawRightString(width - margin - 6, y - 6, fmt_money(value, layout))
        y -= 15
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(width - margin - 110, y - 10, layout.total_label)
    c.drawRightString(width - margin - 6, y - 10, fmt_money(inv.total, layout))

    c.setFont("Helvetica", 8)
    c.setFillColor(colors.grey)
    c.drawString(margin, 50, f"Thank you for your business. Amounts in {inv.currency}.")
    c.save()
    return buf.getvalue()


def to_scan(pdf_bytes: bytes, rng: random.Random) -> bytes:
    """Rasterize each page and add skew, blur, noise and JPEG artefacts. No text layer."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[Image.Image] = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
        img = img.rotate(rng.uniform(-2.0, 2.0), expand=True, fillcolor=255)
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
        arr = np.asarray(img, dtype=np.int16)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 12, arr.shape)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
        jpg = io.BytesIO()
        img.save(jpg, format="JPEG", quality=55)
        pages.append(Image.open(jpg).convert("RGB"))
    out = io.BytesIO()
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--scanned", type=int, default=10)
    parser.add_argument("--multipage", type=int, default=4)
    parser.add_argument("--dev", type=int, default=10, help="invoices held for prompt tuning")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pdf_dir, label_dir = ROOT / "pdfs", ROOT / "labels"
    pdf_dir.mkdir(exist_ok=True)
    label_dir.mkdir(exist_ok=True)

    ids = [f"inv_{i:03d}" for i in range(1, args.count + 1)]
    scanned = set(rng.sample(ids, args.scanned))
    multipage = set(rng.sample(ids, args.multipage))
    # Dev set: a fixed slice with a mix of digital and scanned invoices.
    dev = set(rng.sample(sorted(set(ids) - scanned), args.dev - 2)) | set(
        rng.sample(sorted(scanned), 2)
    )

    manifest = []
    for n, doc_id in enumerate(ids, start=1):
        layout = LAYOUTS[(n - 1) % len(LAYOUTS)]
        inv = make_invoice(rng, layout, n, many_lines=doc_id in multipage)
        pdf = render_pdf(inv, layout)
        if doc_id in scanned:
            pdf = to_scan(pdf, rng)
        (pdf_dir / f"{doc_id}.pdf").write_bytes(pdf)
        (label_dir / f"{doc_id}.json").write_text(
            json.dumps(inv.model_dump(mode="json"), indent=2) + "\n"
        )
        manifest.append(
            {
                "id": doc_id,
                "source": "synthetic",
                "layout": layout.name,
                "scanned": doc_id in scanned,
                "pages": fitz.open(stream=pdf, filetype="pdf").page_count,
                "split": "dev" if doc_id in dev else "test",
            }
        )

    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    n_dev = sum(m["split"] == "dev" for m in manifest)
    print(
        f"Wrote {len(manifest)} invoices ({len(scanned)} scanned, {len(multipage)} multi-page, "
        f"{n_dev} dev / {len(manifest) - n_dev} test) to {pdf_dir}"
    )


if __name__ == "__main__":
    main()
