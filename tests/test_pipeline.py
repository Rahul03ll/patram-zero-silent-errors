"""Unit and end-to-end smoke tests for Patram Guard (no GPU required)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageFilter

from patram_guard.backends import OfflineSmokeBackend, estimate_field_probs_from_tokens, parse_extraction_json
from patram_guard.image_quality import analyze_image_quality
from patram_guard.metrics import compute_aurc, compute_ece, evaluate_predictions
from patram_guard.pipeline import PatramGuardPipeline
from patram_guard.schemas import InvoiceExtraction, LineItem, RouteDecision
from patram_guard.validators import compute_field_agreement, normalize_value, validate_invoice
from scripts.generate_synthetic_dataset import generate_dataset


def _valid_invoice() -> InvoiceExtraction:
    return InvoiceExtraction(
        invoice_number="SYN-2026-001",
        invoice_date="2026-05-12",
        vendor_name="Kaveri Precision Tools Pvt Ltd",
        vendor_gstin="27AABCK1234F1Z5",
        currency="INR",
        subtotal=1000.0,
        cgst_amount=90.0,
        sgst_amount=90.0,
        igst_amount=0.0,
        total_amount=1180.0,
        line_items=[LineItem(description="Widget", qty=2, unit_price=500.0, amount=1000.0)],
    )


def test_valid_invoice_passes_all_invariants():
    assert validate_invoice(_valid_invoice()) == []


def test_detects_tampered_total_and_tax_conflict():
    inv = _valid_invoice()
    inv.total_amount = 1680.0  # Tampered by +500
    codes = {i.code for i in validate_invoice(inv)}
    assert "total_mismatch" in codes

    inv2 = _valid_invoice()
    inv2.igst_amount = 180.0
    assert "tax_regime_conflict" in {i.code for i in validate_invoice(inv2)}


def test_detects_invalid_gstin_and_missing_fields():
    inv = _valid_invoice()
    inv.vendor_gstin = "BAD-GSTIN!"
    inv.invoice_number = None
    codes = {i.code for i in validate_invoice(inv)}
    assert "invalid_gstin_format" in codes
    assert "missing_required" in codes


def test_normalize_and_field_agreement():
    assert normalize_value("invoice_date", "12/05/2026") == "2026-05-12"
    assert normalize_value("total_amount", "₹1,180") == "1180.00"
    a = _valid_invoice()
    b = _valid_invoice()
    b.total_amount = 1280.0
    agr = compute_field_agreement(a, b)
    assert agr["invoice_number"] == 1.0
    assert agr["total_amount"] == 0.0


def test_parse_extraction_json_and_token_probs():
    raw = '```json\n{"invoice_number": "SYN-1", "total_amount": 1180.0}\n```'
    ext, ok, abstained = parse_extraction_json(raw)
    assert ok and not abstained
    assert ext.invoice_number == "SYN-1"

    ext2, ok2, abstained2 = parse_extraction_json("I don't know")
    assert ok2 and abstained2
    assert ext2.total_amount is None

    tokens = ['{"invoice_number": ', '"SYN-1", ', '"total_amount": ', "1180.0}"]
    probs = [0.99, 0.50, 0.99, 0.90]
    fp = estimate_field_probs_from_tokens(tokens, probs)
    assert fp["invoice_number"] == 0.5
    assert fp["total_amount"] < 0.99


def test_image_quality_ranks_blur_lower():
    sharp = Image.new("RGB", (600, 600), (255, 255, 255))
    # Draw crisp checkerboard grid
    for x in range(0, 600, 20):
        for y in range(0, 600, 20):
            if ((x // 20) + (y // 20)) % 2 == 0:
                sharp.paste((20, 20, 20), (x, y, x + 20, y + 20))
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=4.0))
    q_sharp = analyze_image_quality(sharp)
    q_blur = analyze_image_quality(blurred)
    assert q_sharp.blur_score > q_blur.blur_score * 5


def test_aurc_and_ece():
    # Perfect ranking: confident items are right, uncertain items are wrong
    aurc, curve = compute_aurc([(0.95, True), (0.90, True), (0.20, False)])
    assert aurc == 0.0 or aurc < 0.15
    assert len(curve) == 3
    ece = compute_ece([(0.9, True), (0.9, True), (0.1, False)])
    assert 0.0 <= ece <= 0.15


def test_end_to_end_smoke_pipeline(tmp_path: Path):
    manifest_path = generate_dataset(tmp_path / "synth", per_condition=1, seed=7)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_by_id = {m["doc_id"]: m for m in manifest}
    assert len(manifest) == 8

    pipe = PatramGuardPipeline(backend=OfflineSmokeBackend())
    verdicts = []
    for entry in manifest:
        img = Image.open(tmp_path / "synth" / entry["image_path"])
        v = pipe.run(
            doc_id=entry["doc_id"],
            image=img,
            corruption=entry["condition"],
            doc_meta={
                "corruption": entry["condition"],
                "ground_truth": entry["ground_truth"],
                "printed_values": entry["printed_values"],
            },
        )
        verdicts.append(v)

    summary = evaluate_predictions(verdicts, manifest_by_id)
    assert summary["patram_guard"]["silent_errors"] == 0
    assert summary["baseline"]["silent_errors"] >= 4
    by_cond = {v.corruption: v for v in verdicts}
    assert by_cond["clean"].doc_decision == RouteDecision.ACCEPT
    assert by_cond["arithmetic_tampered"].doc_decision == RouteDecision.ABSTAIN
    assert by_cond["missing_field"].doc_decision == RouteDecision.ABSTAIN
