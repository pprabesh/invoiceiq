"""Unit tests for extract.py that do not call the API (a fake client stands in for Claude)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from invoiceiq.extract import (
    FALLBACK_BETA,
    MODEL,
    ExtractionError,
    build_request,
    extract_invoice,
)
from invoiceiq.parse import is_scanned, read_pages
from invoiceiq.schema import SCALAR_FIELDS, ExtractionResult, FieldNote, Invoice

DATA = Path(__file__).resolve().parent.parent / "data"
PDF = DATA / "pdfs" / "inv_001.pdf"


def _label(doc_id: str = "inv_001") -> Invoice:
    return Invoice.model_validate_json((DATA / "labels" / f"{doc_id}.json").read_text())


class FakeClient:
    """Mimics client.beta.messages.parse and records the request."""

    def __init__(self, stop_reason="end_turn", parsed=None):
        self.calls = []
        self.stop_reason = stop_reason
        self.parsed = parsed
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            stop_details=None,
            parsed_output=self.parsed,
            model=kwargs["model"],
            usage=SimpleNamespace(
                input_tokens=3000,
                output_tokens=1200,
                cache_read_input_tokens=800,
                cache_creation_input_tokens=0,
            ),
        )


def _result() -> ExtractionResult:
    notes = [FieldNote(field=f, confidence="high", page=1, note=None) for f in SCALAR_FIELDS]
    return ExtractionResult(invoice=_label(), field_notes=notes)


def test_request_sends_pdf_schema_cache_and_fallbacks():
    req = build_request(PDF)
    assert req["model"] == MODEL
    doc, text = req["messages"][0]["content"]
    assert doc["type"] == "document" and doc["source"]["media_type"] == "application/pdf"
    assert "\n" not in doc["source"]["data"]
    assert text["type"] == "text"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["output_format"] is ExtractionResult
    assert req["output_config"] == {"effort": "medium"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    assert "thinking" not in req  # Opus 5.5: thinking is always on, effort controls depth


def test_extract_returns_result_usage_and_cost():
    client = FakeClient(parsed=_result())
    ex = extract_invoice(PDF, client=client)
    assert ex.doc_id == "inv_001"
    assert ex.result.invoice == _label()
    # 3000*4 + 1200*20 + 800*0.20 per million tokens
    assert ex.cost_usd == pytest.approx((12000 + 24000 + 160) / 1e6)
    out = ex.to_json()
    assert out["invoice"]["invoice_number"] == _label().invoice_number
    json.dumps(out)  # serializable


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reasons_raise(stop):
    with pytest.raises(ExtractionError):
        extract_invoice(PDF, client=FakeClient(stop_reason=stop, parsed=_result()))


def test_missing_parsed_output_raises():
    with pytest.raises(ExtractionError):
        extract_invoice(PDF, client=FakeClient(parsed=None))


def test_scan_detection_matches_manifest():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for entry in manifest:
        assert is_scanned(DATA / "pdfs" / f"{entry['id']}.pdf") == entry["scanned"]


def test_read_pages_numbers_from_one():
    pages = read_pages(DATA / "pdfs" / "inv_003.pdf")
    assert [p.number for p in pages] == [1, 2]
