"""Strict Pydantic schemas for Patram Guard invoice extraction and evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RouteDecision(str, Enum):
    ACCEPT = "ACCEPT"
    FLAG_REVIEW = "FLAG_REVIEW"
    ABSTAIN = "ABSTAIN"


class LineItem(BaseModel):
    description: str
    qty: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class InvoiceExtraction(BaseModel):
    """Target structured fields for synthetic Indian B2B GST-style invoices."""

    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None  # YYYY-MM-DD preferred
    vendor_name: Optional[str] = None
    vendor_gstin: Optional[str] = None  # Synthetic format only in benchmark
    currency: Optional[str] = "INR"
    subtotal: Optional[float] = None
    cgst_amount: Optional[float] = None
    sgst_amount: Optional[float] = None
    igst_amount: Optional[float] = None
    total_amount: Optional[float] = None
    line_items: List[LineItem] = Field(default_factory=list)


CRITICAL_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "invoice_date",
    "vendor_name",
    "vendor_gstin",
    "subtotal",
    "cgst_amount",
    "sgst_amount",
    "total_amount",
)


class ImageQualityReport(BaseModel):
    width: int
    height: int
    blur_score: float = Field(..., description="Variance of discrete Laplacian (higher = sharper)")
    contrast_std: float = Field(..., description="Grayscale std-dev in [0, 255]")
    mean_brightness: float
    clipped_ratio: float = Field(..., description="Fraction of pixels <=5 or >=250")
    quality_score: float = Field(..., ge=0.0, le=1.0)
    warnings: List[str] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    code: str
    severity: str  # "error" | "warn"
    field: str
    message: str


class FieldConfidence(BaseModel):
    field: str
    value: Optional[str | float] = None
    model_confidence: float = Field(..., ge=0.0, le=1.0)
    agreement_score: float = Field(..., ge=0.0, le=1.0)
    final_confidence: float = Field(..., ge=0.0, le=1.0)
    decision: RouteDecision
    reasons: List[str] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    """Raw output from a model backend."""

    raw_text: str
    extraction: InvoiceExtraction
    field_token_probs: Dict[str, float] = Field(default_factory=dict)
    mean_token_prob: float = 0.0
    min_token_prob: float = 0.0
    parse_ok: bool = True
    latency_ms: float = 0.0
    abstained_raw: bool = False


class GuardVerdict(BaseModel):
    doc_id: str
    corruption: str
    backend_name: str
    image_quality: ImageQualityReport
    baseline_extraction: InvoiceExtraction
    baseline_parse_ok: bool
    baseline_abstained: bool
    final_extraction: InvoiceExtraction
    issues: List[ValidationIssue] = Field(default_factory=list)
    field_confidences: Dict[str, FieldConfidence] = Field(default_factory=dict)
    doc_confidence: float = Field(..., ge=0.0, le=1.0)
    doc_decision: RouteDecision
    self_consistency_ran: bool = False
    reasons: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
