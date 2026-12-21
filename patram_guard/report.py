"""Report exporters: JSON, Markdown summary, and standalone HTML viewer with SVG Risk-Coverage curve."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from .schemas import GuardVerdict


def _build_rc_svg(curve: List[Dict[str, float]], width: int = 560, height: int = 240) -> str:
    if not curve:
        return "<p>No curve data</p>"
    pad_l, pad_r, pad_t, pad_b = 48, 20, 18, 36
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    pts = []
    for p in curve:
        x = pad_l + p["coverage"] * pw
        y = pad_t + (1.0 - p["risk"]) * ph
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)

    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;border:1px solid #334155;">
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#64748b" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#64748b" stroke-width="1"/>
  <text x="{pad_l+pw/2}" y="{height-8}" fill="#cbd5e1" font-size="11" text-anchor="middle">Coverage (accepted fraction)</text>
  <text x="14" y="{pad_t+ph/2}" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t+ph/2})">Selective Accuracy</text>
  <text x="{pad_l-6}" y="{pad_t+4}" fill="#94a3b8" font-size="10" text-anchor="end">100%</text>
  <text x="{pad_l-6}" y="{pad_t+ph/2+3}" fill="#94a3b8" font-size="10" text-anchor="end">50%</text>
  <text x="{pad_l-6}" y="{pad_t+ph+3}" fill="#94a3b8" font-size="10" text-anchor="end">0%</text>
  <text x="{pad_l}" y="{pad_t+ph+14}" fill="#94a3b8" font-size="10" text-anchor="middle">0%</text>
  <text x="{pad_l+pw/2}" y="{pad_t+ph+14}" fill="#94a3b8" font-size="10" text-anchor="middle">50%</text>
  <text x="{pad_l+pw}" y="{pad_t+ph+14}" fill="#94a3b8" font-size="10" text-anchor="middle">100%</text>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{polyline}"/>
</svg>
""".strip()


def write_reports(
    summary: Dict[str, Any],
    verdicts: List[GuardVerdict],
    out_dir: Path,
    is_real_model: bool,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_banner = (
        "REAL PATRAM 1.5 MODEL EVALUATION"
        if is_real_model
        else "OFFLINE SMOKE TEST ONLY — NOT REAL PATRAM 1.5 BENCHMARK RESULTS"
    )

    json_path = out_dir / "eval_report.json"
    json_path.write_text(
        json.dumps(
            {
                "mode": mode_banner,
                "is_real_model": is_real_model,
                "summary": summary,
                "verdicts": [v.model_dump() for v in verdicts],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    b = summary["baseline"]
    g = summary["patram_guard"]

    md_lines = [
        f"# Patram Guard Evaluation Report",
        "",
        f"> **{mode_banner}**  ",
        f"> Backend: `{summary['backend']}` | Documents: **{summary['n_docs']}**",
        "",
        "## Headline: Raw Baseline vs. Patram Guard",
        "",
        "| Metric | Raw Baseline | Patram Guard | Delta / Note |",
        "|---|---:|---:|---|",
        f"| Coverage (auto-accepted) | {b['coverage']*100:.1f}% | {g['coverage']*100:.1f}% | Remaining routed to review/abstain |",
        f"| Selective Accuracy (on accepted) | {b['selective_accuracy']*100:.1f}% | {g['selective_accuracy']*100:.1f}% | Higher = safer automation |",
        f"| Silent Errors (count) | {b['silent_errors']} | {g['silent_errors']} | **{g['silent_error_reduction']*100:.1f}% reduction** |",
        f"| Silent Error Rate | {b['silent_error_rate']*100:.1f}% | {g['silent_error_rate']*100:.1f}% | Lower is better |",
        f"| Error Catch Recall | — | {g['error_catch_recall']*100:.1f}% | Bad docs stopped before silent pass |",
        f"| AURC (risk-coverage area) | — | {g['aurc']:.4f} | Lower is better |",
        f"| ECE (calibration error) | — | {g['ece']:.4f} | Lower is better |",
        f"| 2nd-Pass Trigger Rate | 0.0% | {g['second_pass_rate']*100:.1f}% | Selective compute overhead |",
        f"| Avg Latency (ms/doc) | — | {g['avg_latency_ms']:.1f} | Includes quality gate + routing |",
        "",
        "## Breakdown by Document Condition",
        "",
        "| Condition | Docs | Baseline Correct | Baseline Silent Err | Guard Accepted (Correct) | Guard Silent Err | Caught (Flag/Abstain) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, row in summary["per_corruption"].items():
        md_lines.append(
            f"| `{cond}` | {row['count']} | {row['baseline_correct']} | {row['baseline_silent_errors']} | "
            f"{row['guard_accepted']} ({row['guard_accepted_correct']}) | {row['guard_silent_errors']} | "
            f"{row['guard_flagged_or_abstained']} |"
        )
    md_path = out_dir / "eval_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Standalone HTML report
    svg = _build_rc_svg(summary.get("risk_coverage_curve", []))
    rows_html = []
    badge_color = {"ACCEPT": "#16a34a", "FLAG_REVIEW": "#d97706", "ABSTAIN": "#dc2626"}
    for v in verdicts:
        c_hex = badge_color.get(v.doc_decision.value, "#64748b")
        reasons_txt = "; ".join(v.reasons) if v.reasons else "All quality, agreement, and arithmetic checks passed."
        rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(v.doc_id)}</code></td>"
            f"<td><code>{html.escape(v.corruption)}</code></td>"
            f"<td>{v.image_quality.quality_score:.2f}</td>"
            f"<td>{v.doc_confidence:.2f}</td>"
            f"<td><span style='background:{c_hex};color:#fff;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600'>{v.doc_decision.value}</span></td>"
            f"<td>{'Yes' if v.self_consistency_ran else 'No'}</td>"
            f"<td style='font-size:12px;color:#cbd5e1'>{html.escape(reasons_txt)}</td>"
            f"</tr>"
        )

    banner_bg = "#14532d" if is_real_model else "#78350f"
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Patram Guard — Track 3 Evaluation Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#020617; color:#f1f5f9; margin:0; padding:24px; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  .banner {{ background:{banner_bg}; padding:10px 14px; border-radius:8px; font-weight:600; font-size:13px; margin-bottom:18px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .label {{ color:#94a3b8; font-size:12px; }}
  .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#0f172a; border-radius:10px; overflow:hidden; margin-top:16px; }}
  th, td {{ padding:10px; border-bottom:1px solid #1e293b; text-align:left; font-size:13px; }}
  th {{ background:#1e293b; color:#cbd5e1; }}
  code {{ color:#7dd3fc; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Patram Guard — Zero Silent Errors (Track 3)</h1>
  <div class="banner">{html.escape(mode_banner)} &nbsp;|&nbsp; Backend: {html.escape(summary['backend'])} &nbsp;|&nbsp; {summary['n_docs']} Synthetic Docs</div>
  <div class="grid">
    <div class="card"><div class="label">Baseline Silent Errors</div><div class="val">{b['silent_errors']} / {summary['n_docs']}</div></div>
    <div class="card"><div class="label">Guard Silent Errors</div><div class="val">{g['silent_errors']} / {summary['n_docs']}</div></div>
    <div class="card"><div class="label">Silent Error Reduction</div><div class="val">{g['silent_error_reduction']*100:.1f}%</div></div>
    <div class="card"><div class="label">Selective Accuracy</div><div class="val">{g['selective_accuracy']*100:.1f}%</div></div>
    <div class="card"><div class="label">Coverage</div><div class="val">{g['coverage']*100:.1f}%</div></div>
    <div class="card"><div class="label">Error Catch Recall</div><div class="val">{g['error_catch_recall']*100:.1f}%</div></div>
  </div>
  <h2>Selective Accuracy vs. Coverage Curve</h2>
  {svg}
  <h2>Per-Document Verdicts</h2>
  <table>
    <thead><tr><th>Doc</th><th>Condition</th><th>Scan Q</th><th>Conf</th><th>Decision</th><th>2nd Pass</th><th>Reasons</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</div>
</body>
</html>"""
    html_path = out_dir / "eval_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {"json": json_path, "md": md_path, "html": html_path}
