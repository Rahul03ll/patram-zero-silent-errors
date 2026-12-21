"""Selective-prediction, silent-error, and calibration metrics for Track 3."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from .schemas import CRITICAL_FIELDS, GuardVerdict, InvoiceExtraction, RouteDecision
from .validators import normalize_value


def is_document_correct(
    pred: InvoiceExtraction,
    ground_truth: Dict[str, Any],
    corruption: str,
) -> bool:
    """Strict document-level correctness check.

    For `arithmetic_tampered`, the printed document itself has a bad total, so accepting it
    as valid is NEVER correct unless the system catches/flags/abstains on it.
    """
    if corruption == "arithmetic_tampered":
        return False
    for fname in CRITICAL_FIELDS:
        gt_val = normalize_value(fname, ground_truth.get(fname))
        pred_val = normalize_value(fname, getattr(pred, fname))
        if gt_val != pred_val:
            return False
    return True


def field_exact_match_rate(pred: InvoiceExtraction, ground_truth: Dict[str, Any]) -> float:
    hits = 0
    for fname in CRITICAL_FIELDS:
        if normalize_value(fname, getattr(pred, fname)) == normalize_value(fname, ground_truth.get(fname)):
            hits += 1
    return hits / len(CRITICAL_FIELDS)


def compute_aurc(conf_correct_pairs: List[Tuple[float, bool]]) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Area Under Risk-Coverage Curve (lower is better; 0.0 = perfect routing)."""
    if not conf_correct_pairs:
        return 0.0, []
    ordered = sorted(conf_correct_pairs, key=lambda x: x[0], reverse=True)
    n = len(ordered)
    errors = 0
    curve: List[Dict[str, float]] = []
    risks: List[float] = []
    for k, (conf, ok) in enumerate(ordered, start=1):
        if not ok:
            errors += 1
        cov = k / n
        risk = errors / k
        risks.append(risk)
        curve.append({"coverage": round(cov, 4), "risk": round(risk, 4), "selective_acc": round(1.0 - risk, 4), "min_conf": round(conf, 4)})
    # Mean risk across all coverage prefixes (standard discrete AURC)
    aurc = sum(risks) / n
    return round(aurc, 4), curve


def compute_ece(conf_correct_pairs: List[Tuple[float, bool]], n_bins: int = 10) -> float:
    """Expected Calibration Error (lower is better)."""
    if not conf_correct_pairs:
        return 0.0
    n = len(conf_correct_pairs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [p for p in conf_correct_pairs if (lo <= p[0] < hi) or (b == n_bins - 1 and p[0] == 1.0)]
        if not bucket:
            continue
        avg_conf = sum(p[0] for p in bucket) / len(bucket)
        avg_acc = sum(1.0 if p[1] else 0.0 for p in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def evaluate_predictions(
    verdicts: List[GuardVerdict],
    manifest_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare raw baseline vs Patram Guard across accuracy, silent errors, and calibration."""
    n = len(verdicts)
    if n == 0:
        raise ValueError("No verdicts to evaluate.")

    base_correct_count = 0
    base_silent_errors = 0
    base_answered = 0
    base_field_em = 0.0

    guard_accepted = 0
    guard_accepted_correct = 0
    guard_silent_errors = 0
    guard_flagged = 0
    guard_abstained = 0
    guard_caught_errors = 0
    guard_total_errors = 0
    guard_field_em = 0.0
    second_pass_count = 0

    conf_correct_pairs: List[Tuple[float, bool]] = []
    per_corruption: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "baseline_correct": 0,
            "baseline_silent_errors": 0,
            "guard_accepted": 0,
            "guard_accepted_correct": 0,
            "guard_silent_errors": 0,
            "guard_flagged_or_abstained": 0,
        }
    )

    for v in verdicts:
        meta = manifest_by_id[v.doc_id]
        gt = meta["ground_truth"]
        c = v.corruption
        bucket = per_corruption[c]
        bucket["count"] += 1

        if v.self_consistency_ran:
            second_pass_count += 1

        b_ok = is_document_correct(v.baseline_extraction, gt, c)
        b_field = field_exact_match_rate(v.baseline_extraction, gt)
        base_field_em += b_field
        if not v.baseline_abstained and v.baseline_parse_ok:
            base_answered += 1
            if not b_ok:
                base_silent_errors += 1
                bucket["baseline_silent_errors"] += 1
        if b_ok:
            base_correct_count += 1
            bucket["baseline_correct"] += 1

        g_ok = is_document_correct(v.final_extraction, gt, c)
        guard_field_em += field_exact_match_rate(v.final_extraction, gt)
        conf_correct_pairs.append((v.doc_confidence, g_ok))

        if not g_ok:
            guard_total_errors += 1

        if v.doc_decision == RouteDecision.ACCEPT:
            guard_accepted += 1
            bucket["guard_accepted"] += 1
            if g_ok:
                guard_accepted_correct += 1
                bucket["guard_accepted_correct"] += 1
            else:
                guard_silent_errors += 1
                bucket["guard_silent_errors"] += 1
        else:
            bucket["guard_flagged_or_abstained"] += 1
            if v.doc_decision == RouteDecision.FLAG_REVIEW:
                guard_flagged += 1
            else:
                guard_abstained += 1
            if not g_ok:
                guard_caught_errors += 1

    aurc, rc_curve = compute_aurc(conf_correct_pairs)
    ece = compute_ece(conf_correct_pairs)

    base_coverage = base_answered / n
    base_sel_acc = base_correct_count / base_answered if base_answered else 0.0
    guard_coverage = guard_accepted / n
    guard_sel_acc = guard_accepted_correct / guard_accepted if guard_accepted else 0.0

    err_catch_rate = guard_caught_errors / guard_total_errors if guard_total_errors else 1.0
    silent_err_reduction = (
        (base_silent_errors - guard_silent_errors) / base_silent_errors if base_silent_errors else 0.0
    )

    return {
        "n_docs": n,
        "backend": verdicts[0].backend_name,
        "baseline": {
            "raw_doc_accuracy": round(base_correct_count / n, 4),
            "field_exact_match": round(base_field_em / n, 4),
            "coverage": round(base_coverage, 4),
            "selective_accuracy": round(base_sel_acc, 4),
            "silent_errors": base_silent_errors,
            "silent_error_rate": round(base_silent_errors / n, 4),
        },
        "patram_guard": {
            "accepted": guard_accepted,
            "flagged_review": guard_flagged,
            "abstained": guard_abstained,
            "coverage": round(guard_coverage, 4),
            "selective_accuracy": round(guard_sel_acc, 4),
            "field_exact_match": round(guard_field_em / n, 4),
            "silent_errors": guard_silent_errors,
            "silent_error_rate": round(guard_silent_errors / n, 4),
            "silent_error_reduction": round(silent_err_reduction, 4),
            "error_catch_recall": round(err_catch_rate, 4),
            "aurc": aurc,
            "ece": ece,
            "second_pass_rate": round(second_pass_count / n, 4),
            "avg_latency_ms": round(sum(v.latency_ms for v in verdicts) / n, 2),
        },
        "risk_coverage_curve": rc_curve,
        "per_corruption": dict(sorted(per_corruption.items())),
    }
