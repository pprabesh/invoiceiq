"""Extract an Invoice from a PDF with Claude.

    uv run python -m invoiceiq.extract data/pdfs/inv_001.pdf       # one file, prints JSON
    uv run python -m invoiceiq.extract --split dev                  # dev set -> outputs/
    uv run python -m invoiceiq.extract --all --workers 4            # everything

How it works:
1. The PDF is sent to Claude as a base64 `document` block. Claude sees both the text layer
   and an image of each page, so scanned invoices work without a separate OCR step.
2. `messages.parse(output_format=ExtractionResult)` turns the Pydantic schema into a JSON
   Schema that constrains Claude's answer (structured output), then validates the reply
   back into an `ExtractionResult` object.
3. The system prompt is the same for every invoice, so it is cached (prompt caching):
   later calls read it from the cache at a fraction of the price.
4. On Sonnet and Opus, `fallbacks="default"` lets the API retry on another model if a safety
   check declines a request, so one odd invoice does not stop a batch run. (Haiku has no
   server-side fallback; a decline there raises ExtractionError.)

The default model is Claude Haiku 5.5, the cheapest: about $0.001 per invoice. Pass
`--model sonnet` or `--model opus` to compare; the eval (step 4) reports accuracy and cost
for each so the choice is based on data.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from invoiceiq.schema import ExtractionResult

MODELS = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}
MODEL = MODELS["haiku"]
EFFORT = "medium"
# Models that accept the server-side `fallbacks` parameter.
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5"}
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens, from the Anthropic pricing page (December 2026).
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs"

SYSTEM_PROMPT = """\
You extract data from vendor invoices for an accounts-payable team. Your output is posted
to the accounting system after a clerk reviews anything you are unsure about, so a wrong
value that looks confident is worse than a value marked as uncertain.

Rules:
- Copy identifiers (invoice number, PO number, tax ID) exactly as printed.
- Dates: return ISO dates (YYYY-MM-DD). Infer day/month order from the document: European
  and UK invoices write day first (04/03/2026 is 4 March). If the order is genuinely
  ambiguous, pick the most likely reading and mark the field medium or low confidence.
- Numbers: return plain numbers. "1.234,56" on a European invoice is 1234.56.
- currency: the ISO 4217 code (USD, EUR, GBP), even if the invoice prints a symbol.
- discount: a positive number, or null if there is no discount line.
- shipping: the shipping, freight or delivery charge below the subtotal, or null if none.
- tax: the total tax amount; 0 if the invoice shows no tax.
- Optional fields (due_date, po_number, vendor_tax_id, discount, shipping, payment_terms):
  use null when the value is not printed. Never compute or guess a value that is not on the
  page.
  Do not derive due_date from payment terms.
- Addresses: join the printed lines with ", ".
- line_items: every billed line on every page, in order. Do not include subtotal, discount,
  shipping, tax or total rows as line items.

field_notes: one entry for every Invoice field (use the field name, e.g. "total", and
"line_items" for the table). Set confidence to:
- high: clearly printed and unambiguous.
- medium: readable but needed interpretation (date order, blurry digit, unusual label).
- low: hard to read, possibly missing, or inconsistent with other values on the page.
Give the 1-based page number the value came from, and a short note when not high.
"""

USER_PROMPT = "Extract the invoice in this PDF."


class ExtractionError(RuntimeError):
    """Claude did not return a usable ExtractionResult."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def cost_usd(self, model: str) -> float:
        p = PRICES.get(model)
        if p is None:
            return float("nan")
        return (
            self.input_tokens * p["input"]
            + self.output_tokens * p["output"]
            + self.cache_read_tokens * p["cache_read"]
            + self.cache_write_tokens * p["cache_write"]
        ) / 1_000_000


@dataclass
class Extraction:
    doc_id: str
    result: ExtractionResult
    model: str
    seconds: float
    usage: Usage = field(default_factory=Usage)

    @property
    def cost_usd(self) -> float:
        return self.usage.cost_usd(self.model)

    def to_json(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "model": self.model,
            "seconds": round(self.seconds, 2),
            "cost_usd": round(self.cost_usd, 5),
            "usage": asdict(self.usage),
            **self.result.model_dump(mode="json"),
        }

    @classmethod
    def from_json(cls, data: dict) -> Extraction:
        """Load a saved outputs/<model>/<doc_id>.json without calling the API again."""
        return cls(
            doc_id=data["doc_id"],
            result=ExtractionResult.model_validate(
                {"invoice": data["invoice"], "field_notes": data["field_notes"]}
            ),
            model=data["model"],
            seconds=data.get("seconds", 0.0),
            usage=Usage(**data.get("usage", {})),
        )


def _pdf_block(pdf_path: Path) -> dict:
    data = base64.standard_b64encode(pdf_path.read_bytes()).decode("ascii")
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": data},
    }


def build_request(pdf_path: Path, model: str = MODEL, effort: str = EFFORT) -> dict:
    """The keyword arguments for client.beta.messages.parse (kept separate so tests can
    check the request without calling the API)."""
    model = MODELS.get(model, model)
    request = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {
                "role": "user",
                "content": [_pdf_block(pdf_path), {"type": "text", "text": USER_PROMPT}],
            }
        ],
        "output_config": {"effort": effort},
        "output_format": ExtractionResult,
    }
    if model in FALLBACK_MODELS:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


def extract_invoice(
    pdf_path: str | Path,
    client: anthropic.Anthropic | None = None,
    model: str = MODEL,
    effort: str = EFFORT,
) -> Extraction:
    pdf_path = Path(pdf_path)
    model = MODELS.get(model, model)
    client = client or anthropic.Anthropic()
    start = time.perf_counter()
    response = client.beta.messages.parse(**build_request(pdf_path, model, effort))
    seconds = time.perf_counter() - start

    if response.stop_reason == "refusal":
        raise ExtractionError(f"{pdf_path.name}: request declined ({response.stop_details})")
    if response.stop_reason == "max_tokens":
        raise ExtractionError(f"{pdf_path.name}: output hit max_tokens before finishing")
    if response.parsed_output is None:
        raise ExtractionError(f"{pdf_path.name}: no parsed output (stop={response.stop_reason})")

    u = response.usage
    usage = Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )
    return Extraction(
        doc_id=pdf_path.stem,
        result=response.parsed_output,
        model=response.model or model,
        seconds=seconds,
        usage=usage,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _select(args: argparse.Namespace) -> list[Path]:
    if args.files:
        return [Path(f) for f in args.files]
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    ids = [m["id"] for m in manifest if args.all or m["split"] == args.split]
    return [ROOT / "data" / "pdfs" / f"{i}.pdf" for i in ids]


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Extract invoices with Claude")
    parser.add_argument("files", nargs="*", help="PDF files (default: a split from the manifest)")
    parser.add_argument("--split", choices=["dev", "test", "hard"], default="dev")
    parser.add_argument("--all", action="store_true", help="every invoice in the manifest")
    parser.add_argument(
        "--model", default=MODEL, help="haiku (default), sonnet, opus, or a full model id"
    )
    parser.add_argument("--effort", default=EFFORT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    pdfs = _select(args)
    client = anthropic.Anthropic()

    if len(pdfs) == 1 and args.files:
        ex = extract_invoice(pdfs[0], client, args.model, args.effort)
        print(json.dumps(ex.to_json(), indent=2))
        return

    args.out.mkdir(parents=True, exist_ok=True)

    def run(pdf: Path) -> tuple[str, Extraction | Exception]:
        try:
            return pdf.stem, extract_invoice(pdf, client, args.model, args.effort)
        except (ExtractionError, anthropic.APIError) as e:
            return pdf.stem, e

    total_cost, failures = 0.0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for doc_id, res in pool.map(run, pdfs):
            if isinstance(res, Exception):
                failures += 1
                print(f"  {doc_id}: FAILED {res}", file=sys.stderr)
                continue
            (args.out / f"{doc_id}.json").write_text(json.dumps(res.to_json(), indent=2) + "\n")
            total_cost += res.cost_usd
            low = sum(n.confidence != "high" for n in res.result.field_notes)
            print(f"  {doc_id}: {res.seconds:5.1f}s  ${res.cost_usd:.4f}  {low} fields not high")

    print(f"Done: {len(pdfs) - failures}/{len(pdfs)} ok, ${total_cost:.2f} total -> {args.out}")


if __name__ == "__main__":
    main()
