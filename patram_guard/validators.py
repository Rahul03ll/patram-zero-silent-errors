"""Deterministic invoice invariants and cross-view field agreement checks."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from .schemas import CRITICAL_FIELDS, InvoiceExtraction, ValidationIssue

# Synthetic GSTIN-shaped pattern: 2 digits + 5 uppercase + 4 digits + 1 letter + 1 alnum + Z + 1 alnum
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DMY_DATE_PATTERN = re.compile(r"^(\d{2})[/\-](\d{2})[/\-](\d{4})$")


def normalize_value(field: str, value: Any) -> Optional[str]:
    """Canonicalize values for fair comparison across passes and ground truth."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na", "i don't know", "unknown", "unreadable"}:
        return None
    if field in {"subtotal", "cgst_amount", "sgst_amount", "igst_amount", "total_amount"}:
        cleaned = re.sub(r"[₹$,\s]", "", text)
        try:
            return f"{float(cleaned):.2f}"
        except ValueError:
            return text.lower()
    if field == "invoice_date":
        m = DMY_DATE_PATTERN.match(text)
        if m:
            d, mo, y = m.groups()
            return f"{y}-{mo}-{d}"
        return text
    if field == "vendor_gstin":
        return re.sub(r"\s+", "", text).upper()
    if field == "invoice_number":
        return re.sub(r"\s+", "", text).upper()
    return re.sub(r"\s+", " ", text).lower()


def validate_invoice(ext: InvoiceExtraction, tol: float = 1.0) -> List[ValidationIssue]:
    """Check strict accounting, schema, and format invariants."""
    issues: List[ValidationIssue] = []

    # 1. Missing critical fields
    for fname in ("invoice_number", "invoice_date", "vendor_name", "vendor_gstin", "total_amount"):
        val = getattr(ext, fname)
        if normalize_value(fname, val) is None:
            issues.append(
                ValidationIssue(
                    code="missing_required",
                    severity="error",
                    field=fname,
                    message=f"Required field '{fname}' is missing or abstained.",
                )
            )

    # 2. Negative monetary values
    for fname in ("subtotal", "cgst_amount", "sgst_amount", "igst_amount", "total_amount"):
        val = getattr(ext, fname)
        if val is not None and val < 0:
            issues.append(
                ValidationIssue(
                    code="negative_amount",
                    severity="error",
                    field=fname,
                    message=f"Field '{fname}' cannot be negative ({val}).",
                )
            )

    # 3. Date validity
    if ext.invoice_date:
        norm_date = normalize_value("invoice_date", ext.invoice_date)
        if not norm_date or not ISO_DATE_PATTERN.match(norm_date):
            issues.append(
                ValidationIssue(
                    code="invalid_date_format",
                    severity="error",
                    field="invoice_date",
                    message=f"Unparseable date format: {ext.invoice_date!r}",
                )
            )
        else:
            try:
                dt = datetime.strptime(norm_date, "%Y-%m-%d")
                if dt.year < 2015 or dt.year > 2030:
                    issues.append(
                        ValidationIssue(
                            code="implausible_date",
                            severity="warn",
                            field="invoice_date",
                            message=f"Date year outside plausible range: {norm_date}",
                        )
                    )
            except ValueError:
                issues.append(
                    ValidationIssue(
                        code="invalid_calendar_date",
                        severity="error",
                        field="invoice_date",
                        message=f"Invalid calendar date: {ext.invoice_date!r}",
                    )
                )

    # 4. Synthetic GSTIN structure
    if ext.vendor_gstin:
        g = normalize_value("vendor_gstin", ext.vendor_gstin) or ""
        if not GSTIN_PATTERN.match(g):
            issues.append(
                ValidationIssue(
                    code="invalid_gstin_format",
                    severity="error",
                    field="vendor_gstin",
                    message=f"GSTIN format check failed: {ext.vendor_gstin!r}",
                )
            )

    # 5. Line-item arithmetic checks
    if ext.line_items:
        item_sum = 0.0
        all_have_amount = True
        for idx, item in enumerate(ext.line_items, start=1):
            if item.qty is not None and item.unit_price is not None and item.amount is not None:
                expected = item.qty * item.unit_price
                if abs(expected - item.amount) > tol:
                    issues.append(
                        ValidationIssue(
                            code="line_item_math_mismatch",
                            severity="error",
                            field="line_items",
                            message=(
                                f"Line {idx}: qty({item.qty}) * price({item.unit_price}) = "
                                f"{expected:.2f} != amount({item.amount:.2f})"
                            ),
                        )
                    )
            if item.amount is None:
                all_have_amount = False
            else:
                item_sum += item.amount

        if all_have_amount and ext.subtotal is not None:
            if abs(item_sum - ext.subtotal) > tol:
                issues.append(
                    ValidationIssue(
                        code="subtotal_mismatch",
                        severity="error",
                        field="subtotal",
                        message=f"Sum of line items ({item_sum:.2f}) != subtotal ({ext.subtotal:.2f})",
                    )
                )

    # 6. Tax & grand total arithmetic
    if ext.subtotal is not None and ext.total_amount is not None:
        cgst = ext.cgst_amount or 0.0
        sgst = ext.sgst_amount or 0.0
        igst = ext.igst_amount or 0.0
        if (cgst > 0 or sgst > 0) and igst > 0:
            issues.append(
                ValidationIssue(
                    code="tax_regime_conflict",
                    severity="error",
                    field="igst_amount",
                    message="Both CGST/SGST and IGST are non-zero.",
                )
            )
        if cgst > 0 and sgst > 0 and abs(cgst - sgst) > tol:
            issues.append(
                ValidationIssue(
                    code="cgst_sgst_asymmetry",
                    severity="warn",
                    field="sgst_amount",
                    message=f"CGST ({cgst:.2f}) != SGST ({sgst:.2f})",
                )
            )
        expected_total = ext.subtotal + cgst + sgst + igst
        if abs(expected_total - ext.total_amount) > tol:
            issues.append(
                ValidationIssue(
                    code="total_mismatch",
                    severity="error",
                    field="total_amount",
                    message=(
                        f"subtotal({ext.subtotal:.2f}) + taxes({cgst + sgst + igst:.2f}) = "
                        f"{expected_total:.2f} != total({ext.total_amount:.2f})"
                    ),
                )
            )

    return issues


def compute_field_agreement(
    primary: InvoiceExtraction,
    secondary: InvoiceExtraction,
) -> Dict[str, float]:
    """Compare two independent passes (e.g., original vs contrast-enhanced/cropped)."""
    agreement: Dict[str, float] = {}
    for fname in CRITICAL_FIELDS:
        a = normalize_value(fname, getattr(primary, fname))
        b = normalize_value(fname, getattr(secondary, fname))
        if a is None and b is None:
            agreement[fname] = 1.0  # Consistent abstention
        elif a is None or b is None:
            agreement[fname] = 0.25  # One pass abstained, other guessed
        elif a == b:
            agreement[fname] = 1.0
        else:
            # Partial char overlap for strings; 0.0 for mismatched numbers
            if fname in {"subtotal", "cgst_amount", "sgst_amount", "igst_amount", "total_amount"}:
                agreement[fname] = 0.0
            else:
                set_a, set_b = set(a), set(b)
                jacc = len(set_a & set_b) / max(len(set_a | set_b), 1)
                agreement[fname] = round(0.4 * jacc, 3)
    return agreement
