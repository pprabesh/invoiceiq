"""Tests for the eval's scoring rules and an end-to-end eval run on fake outputs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from invoiceiq.schema import Invoice, LineItem
from invoiceiq.scoring import field_correct, score_invoice, score_items

ROOT = Path(__file__).resolve().parent.parent


def label(doc_id="inv_001") -> Invoice:
    return Invoice.model_validate_json((ROOT / "data" / "labels" / f"{doc_id}.json").read_text())


@pytest.mark.parametrize(
    "name, expected, actual, ok",
    [
        ("total", 1234.56, 1234.56, True),
        ("total", 1234.56, 1234.57, True),  # within a cent
        ("total", 1234.56, 1243.56, False),  # transposed digits
        ("invoice_number", "INV-10037", "inv-10037 ", True),
        ("invoice_number", "INV-10037", "INV-10031", False),
        ("vendor_tax_id", "GB 220 2972 99", "GB220297299", True),
        ("po_number", None, None, True),
        ("po_number", None, "PO-12345", False),  # made-up value
        ("po_number", "PO-12345", None, False),  # missed value
        ("discount", None, 0, True),
        ("shipping", None, 0, True),
        ("shipping", 45.58, None, False),
        ("invoice_date", "2026-04-10", "2026-10-04", False),  # day/month swapped
        ("vendor_address", "Studio 8, Shaun Summit, S6 9RL", "Studio 8 Shaun Summit S6 9RL", True),
        ("vendor_name", "Singh, Slater and Hudson", "Singh Slater & Hudson", True),
        ("vendor_name", "Singh, Slater and Hudson", "Mason, Stewart and Anderson", False),
        ("currency", "EUR", "eur", True),
        ("currency", "EUR", "€", False),
    ],
)
def test_field_rules(name, expected, actual, ok):
    assert field_correct(name, expected, actual) is ok


def test_perfect_prediction_scores_fully_correct():
    s = score_invoice("inv_003", label("inv_003"), label("inv_003"))
    assert s.all_correct and s.errors == []
    assert s.items.f1 == 1.0


def test_missing_and_extra_line_items():
    exp = label("inv_003").line_items
    got = exp[:-2] + [LineItem(description="Subtotal", quantity=1, unit_price=5, amount=5)]
    s = score_items(exp, got)
    assert s.matched == len(exp) - 2
    assert s.recall < 1 and s.precision < 1


def test_wrong_field_is_reported():
    lab = label()
    s = score_invoice("inv_001", lab, lab.model_copy(update={"total": lab.total + 1}))
    assert not s.all_correct
    assert s.errors == [("total", lab.total, lab.total + 1)]


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    """Fake 'haiku' outputs from the labels, break one, and check the metrics."""
    import invoiceiq.extract as extract_mod

    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval

    out = tmp_path / "outputs"
    monkeypatch.setattr(run_eval, "OUTPUT_DIR", out)
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(extract_mod, "OUTPUT_DIR", out)

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    dev = [e["id"] for e in manifest if e["split"] == "dev"]
    (out / "haiku").mkdir(parents=True)
    fields = [*Invoice.model_fields]
    for i, doc_id in enumerate(dev):
        inv = json.loads((ROOT / "data" / "labels" / f"{doc_id}.json").read_text())
        conf = "high"
        if i == 0:
            inv["total"] += 100  # wrong, and Claude is (wrongly) sure
        if i == 1:
            conf = "low"  # right, but unsure -> sent to review
        notes = [{"field": f, "confidence": conf, "page": 1, "note": None} for f in fields]
        payload = {
            "doc_id": doc_id,
            "model": "claude-haiku-5-5",
            "seconds": 2.0,
            "usage": {"input_tokens": 3000, "output_tokens": 1000},
            "invoice": inv,
            "field_notes": notes,
        }
        (out / "haiku" / f"{doc_id}.json").write_text(json.dumps(payload))

    run_eval.main(["--model", "haiku", "--split", "dev"])
    m = json.loads((tmp_path / "results" / "haiku_dev.json").read_text())

    assert m["n_scored"] == 10
    assert m["invoices_fully_correct"] == pytest.approx(0.9)
    # The wrong total breaks the arithmetic rule, so review catches it despite "high".
    assert m["review"]["errors_caught_by_review"] == 1.0
    assert m["review"]["auto_approved"] == 8
    assert m["review"]["auto_approved_with_errors"] == 0
    assert m["cost_per_invoice_usd"] == pytest.approx((3000 * 0.10 + 1000 * 0.50) / 1e6)
    assert (tmp_path / "results" / "summary_dev.md").exists()


def test_cli_help_runs():
    r = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "run_eval.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and "--extract" in r.stdout


def test_hard_split_reports_accuracy_by_trap(tmp_path, monkeypatch, capsys):
    """Simulate the classic mistake: reading 'Balance due' as the total on deposit invoices."""
    import invoiceiq.extract as extract_mod

    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval

    out = tmp_path / "outputs"
    monkeypatch.setattr(run_eval, "OUTPUT_DIR", out)
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(extract_mod, "OUTPUT_DIR", out)

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    hard = [e for e in manifest if e["split"] == "hard"]
    (out / "haiku").mkdir(parents=True)
    fields = [*Invoice.model_fields]
    for e in hard:
        inv = json.loads((ROOT / "data" / "labels" / f"{e['id']}.json").read_text())
        if "deposit" in e["traps"]:
            inv["total"] = round(inv["total"] / 2, 2)
        notes = [{"field": f, "confidence": "high", "page": 1, "note": None} for f in fields]
        payload = {"doc_id": e["id"], "model": "claude-haiku-5-5", "invoice": inv,
                   "field_notes": notes}  # fmt: skip
        (out / "haiku" / f"{e['id']}.json").write_text(json.dumps(payload))

    run_eval.main(["--model", "haiku", "--split", "hard"])
    m = json.loads((tmp_path / "results" / "haiku_hard.json").read_text())

    assert m["n_scored"] == 15
    assert m["by_trap"]["deposit"]["invoices_fully_correct"] == 0
    assert m["by_trap"]["stamp"]["invoices_fully_correct"] == 1
    assert m["review"]["auto_approved_with_errors"] == 0  # the total check catches every one
    assert "Fully correct by trap: " in capsys.readouterr().out
