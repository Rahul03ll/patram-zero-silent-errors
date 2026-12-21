"""Patram Guard multi-signal pipeline: Quality Gate -> Extract -> Self-Consistency -> Invariant Verifier -> Risk Router."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from PIL import Image, ImageEnhance, ImageOps

from .backends import CONSISTENCY_PROMPT, EXTRACTION_SYSTEM_PROMPT, ExtractionBackend
from .image_quality import analyze_image_quality
from .schemas import (
    CRITICAL_FIELDS,
    FieldConfidence,
    GuardVerdict,
    InvoiceExtraction,
    RouteDecision,
    ValidationIssue,
)
from .validators import compute_field_agreement, normalize_value, validate_invoice


def make_verification_view(image: Image.Image) -> Image.Image:
    """Create a mildly enhanced secondary view to test stability on noisy/faded scans."""
    enhanced = ImageOps.autocontrast(image.convert("RGB"), cutoff=1)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.6)
    return enhanced


class PatramGuardPipeline:
    """Wraps any Patram 1.5 backend to eliminate silent extraction errors."""

    def __init__(
        self,
        backend: ExtractionBackend,
        accept_threshold: float = 0.78,
        abstain_threshold: float = 0.45,
        self_consistency_trigger_prob: float = 0.88,
        self_consistency_trigger_quality: float = 0.75,
        always_verify_second_pass: bool = False,
        arithmetic_tolerance: float = 1.0,
    ) -> None:
        self.backend = backend
        self.accept_threshold = accept_threshold
        self.abstain_threshold = abstain_threshold
        self.self_consistency_trigger_prob = self_consistency_trigger_prob
        self.self_consistency_trigger_quality = self_consistency_trigger_quality
        self.always_verify_second_pass = always_verify_second_pass
        self.arithmetic_tolerance = arithmetic_tolerance

    def run(
        self,
        doc_id: str,
        image: Image.Image,
        corruption: str = "unknown",
        doc_meta: Optional[Dict[str, Any]] = None,
    ) -> GuardVerdict:
        t0 = time.perf_counter()

        # 1. Deterministic image quality pre-gate
        iq = analyze_image_quality(image)

        # 2. Primary Patram 1.5 extraction
        primary = self.backend.extract(image, prompt=EXTRACTION_SYSTEM_PROMPT, doc_meta=doc_meta)

        # 3. Deterministic invariant checks on primary extraction
        issues: List[ValidationIssue] = validate_invoice(primary.extraction, tol=self.arithmetic_tolerance)
        has_error = any(i.severity == "error" for i in issues)

        # 4. Selective cross-view self-consistency (saves compute on clean high-confidence docs)
        need_second_pass = (
            self.always_verify_second_pass
            or not primary.parse_ok
            or has_error
            or primary.mean_token_prob < self.self_consistency_trigger_prob
            or iq.quality_score < self.self_consistency_trigger_quality
        )

        agreement: Dict[str, float] = {f: 1.0 for f in CRITICAL_FIELDS}
        self_consistency_ran = False
        final_ext: InvoiceExtraction = primary.extraction.model_copy(deep=True)

        if need_second_pass:
            self_consistency_ran = True
            alt_img = make_verification_view(image)
            secondary = self.backend.extract(alt_img, prompt=CONSISTENCY_PROMPT, doc_meta=doc_meta)
            agreement = compute_field_agreement(primary.extraction, secondary.extraction)
            # Null out conflicting/missing fields conservatively if secondary abstains cleanly
            for fname in CRITICAL_FIELDS:
                if normalize_value(fname, getattr(primary.extraction, fname)) is not None and normalize_value(
                    fname, getattr(secondary.extraction, fname)
                ) is None:
                    # Keep in baseline_extraction for fair diff, abstain in final_extraction
                    setattr(final_ext, fname, None)

        # Re-validate after conservative pass reconciliation
        final_issues = validate_invoice(final_ext, tol=self.arithmetic_tolerance)
        # Merge unique issues by (code, field)
        seen = {(i.code, i.field) for i in final_issues}
        for i in issues:
            if (i.code, i.field) not in seen:
                final_issues.append(i)
                seen.add((i.code, i.field))

        error_fields = {i.field for i in final_issues if i.severity == "error"}
        warn_fields = {i.field for i in final_issues if i.severity == "warn"}

        # 5. Per-field calibrated confidence & routing
        field_confs: Dict[str, FieldConfidence] = {}
        doc_reasons: List[str] = list(iq.warnings)
        if not primary.parse_ok:
            doc_reasons.append("Primary JSON output failed schema parsing")

        for fname in CRITICAL_FIELDS:
            val = getattr(final_ext, fname)
            m_prob = primary.field_token_probs.get(fname, primary.mean_token_prob)
            agr = agreement.get(fname, 1.0)
            reasons: List[str] = []

            if val is None:
                final_conf = 0.0
                decision = RouteDecision.ABSTAIN
                reasons.append("Field null/abstained")
            else:
                # Weighted combination of token prob, cross-view agreement, and scan quality
                if self_consistency_ran:
                    final_conf = 0.40 * m_prob + 0.40 * agr + 0.20 * iq.quality_score
                    if agr < 0.99:
                        reasons.append(f"Cross-view disagreement (agreement={agr:.2f})")
                else:
                    final_conf = 0.70 * m_prob + 0.30 * iq.quality_score

                if fname in error_fields:
                    final_conf *= 0.25
                    reasons.append("Failed hard invariant check")
                elif fname in warn_fields:
                    final_conf *= 0.75
                    reasons.append("Triggered warning invariant")

                if not primary.parse_ok:
                    final_conf *= 0.20
                    reasons.append("Parse error penalty")

                final_conf = max(0.0, min(1.0, round(final_conf, 4)))

                if final_conf >= self.accept_threshold and fname not in error_fields:
                    decision = RouteDecision.ACCEPT
                elif final_conf < self.abstain_threshold or fname in error_fields:
                    decision = RouteDecision.ABSTAIN
                else:
                    decision = RouteDecision.FLAG_REVIEW

            field_confs[fname] = FieldConfidence(
                field=fname,
                value=val,
                model_confidence=round(m_prob, 4),
                agreement_score=round(agr, 4),
                final_confidence=final_conf,
                decision=decision,
                reasons=reasons,
            )

        # 6. Document-level confidence & Zero-Silent-Error routing
        hard_errors = [i for i in final_issues if i.severity == "error"]
        for err in hard_errors:
            doc_reasons.append(f"[{err.code}] {err.message}")

        disagreed_fields = [f for f, a in agreement.items() if self_consistency_ran and a < 0.99]
        if disagreed_fields:
            doc_reasons.append(f"Cross-view mismatch on: {', '.join(disagreed_fields)}")

        non_null_confs = [fc.final_confidence for fc in field_confs.values() if fc.value is not None]
        if not primary.parse_ok or not non_null_confs:
            doc_conf = 0.0
        else:
            # Conservative: blend mean and min so one bad critical field drags doc confidence down
            doc_conf = round(0.45 * (sum(non_null_confs) / len(non_null_confs)) + 0.55 * min(non_null_confs), 4)
            if any(i.code == "missing_required" for i in hard_errors):
                doc_conf = min(doc_conf, 0.25)
            elif any(i.code in {"total_mismatch", "subtotal_mismatch", "line_item_math_mismatch"} for i in hard_errors):
                doc_conf = min(doc_conf, 0.30)

        if not primary.parse_ok or any(fc.decision == RouteDecision.ABSTAIN for fc in field_confs.values()):
            # Missing/hard-error/abstained critical field -> NEVER silently accept
            if any(i.code in {"missing_required", "total_mismatch", "subtotal_mismatch", "line_item_math_mismatch"} for i in hard_errors):
                doc_decision = RouteDecision.ABSTAIN
            else:
                doc_decision = RouteDecision.FLAG_REVIEW if doc_conf >= self.abstain_threshold else RouteDecision.ABSTAIN
        elif any(fc.decision == RouteDecision.FLAG_REVIEW for fc in field_confs.values()) or doc_conf < self.accept_threshold:
            doc_decision = RouteDecision.FLAG_REVIEW
        else:
            doc_decision = RouteDecision.ACCEPT

        return GuardVerdict(
            doc_id=doc_id,
            corruption=corruption,
            backend_name=self.backend.name,
            image_quality=iq,
            baseline_extraction=primary.extraction,
            baseline_parse_ok=primary.parse_ok,
            baseline_abstained=primary.abstained_raw,
            final_extraction=final_ext,
            issues=final_issues,
            field_confidences=field_confs,
            doc_confidence=doc_conf,
            doc_decision=doc_decision,
            self_consistency_ran=self_consistency_ran,
            reasons=doc_reasons,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
