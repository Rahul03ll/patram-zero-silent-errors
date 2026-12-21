# Patram Guard — Demo Video Script (Target: ~2 min 45 sec)

## 0:00 – 0:25 | Hook & The Problem
- Show `data/synthetic/images/doc_21_stamp_occluded.png` and `doc_31_arithmetic_tampered.png` side-by-side.
- **Say:** "In Indian GST accounting, a wrong total accepted silently costs way more than a blank field. Raw VLMs almost always return confident JSON—even under blur, stamps, missing invoice numbers, or tampered math. **Patram Guard** wraps **Patram 1.5 (7B)** so errors never slip through silently."

## 0:25 – 0:55 | Architecture Walkthrough
- Show the ASCII diagram from `README.md` (5 steps).
- **Say:** "Patram 1.5 handles 100% of document reading. Around it, we add four deterministic, zero-hallucination layers: (1) pure-NumPy image quality pre-gate, (2) token-level probability scoring from Patram logits with explicit null abstention, (3) GST, date, GSTIN, and line-item arithmetic invariants, and (4) a selective second pass on an enhanced image view only when something looks risky."

## 0:55 – 1:45 | Live One-Script Evaluation Run
- Show terminal running:
  `python evaluate.py --backend patram_hf --load-in-4bit --out-dir results_real_patram15`
  *(Record this clip from your Colab/Kaggle T4 GPU run so judges see real Patram 1.5 outputs!)*
- Scroll through live per-document decisions:
  - `clean` -> `ACCEPT`
  - `missing_field` -> `ABSTAIN` (never guesses blank invoice number)
  - `arithmetic_tampered` -> `ABSTAIN` (`[total_mismatch]`)
  - `stamp_occluded` / `blur` -> `FLAG_REVIEW` or `ABSTAIN`

## 1:45 – 2:25 | Results & Risk-Coverage Report
- Open `results_real_patram15/eval_report.html` in the browser.
- Point to the 6 headline KPI cards (Baseline Silent Errors vs Guard Silent Errors, Silent Error Reduction, Selective Accuracy, Coverage, Error Catch Recall) and the SVG Risk-Coverage curve.
- Scroll briefly to a caught failure row and read the exact reason string.

## 2:25 – 2:45 | Honest Limitations & Close
- Mention 2 real limits (correlated errors on heavy occlusion; extending validator rules for discounts/cess/Indic scripts).
- Show the public GitHub repo + `WRITEUP.md` + `notebooks/run_patram_guard_colab.ipynb` so judges know they can reproduce everything in one script.
