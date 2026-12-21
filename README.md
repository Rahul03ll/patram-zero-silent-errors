# Patram Guard — Zero Silent Errors (`Track 3`)

**Patram Innovision Hackathon by BharatGen (December 2026)**  
A selective-prediction, self-consistency, and deterministic invariant-verification wrapper around **[`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B)** that prevents wrong Indian B2B invoice values from passing silently into downstream accounting systems.

> **Transparency note:** This repository separates **(1)** offline unit/smoke testing (`--backend offline_smoke`, clearly labeled `NOT REAL PATRAM 1.5 BENCHMARK RESULTS`) from **(2)** real `bharatgenai/Patram1.5-7B` GPU evaluation (`--backend patram_hf` or `--backend patram_openai`). Do **not** cite smoke-test outputs as model performance.

---

## Architecture

```text
Document Image (PNG/JPG)
        │
        ▼
[1] Image Quality Pre-Gate  ──► Laplacian blur, contrast, exposure, warnings
        │
        ▼
[2] Primary Patram 1.5 (7B) ──► Strict JSON + null abstention + token logprobs
        │
        ▼
[3] Deterministic Invariants──► Line-item math, GST/total balance, date & GSTIN syntax
        │
        ▼ (triggered ONLY when scan is degraded, low-conf, or invariant fails)
[4] Cross-View 2nd Pass     ──► Autocontrast/sharpened image + verification prompt
        │                       (measures per-field agreement across views)
        ▼
[5] Calibrated Risk Router  ──► ACCEPT  |  FLAG_REVIEW  |  ABSTAIN
```

---

## Repository Layout

| Path | Purpose |
|---|---|
| `evaluate.py` | **One-script reproducible evaluation runner** (required by judges) |
| `patram_guard/schemas.py` | Strict Pydantic schemas for extractions, issues, confidence, verdicts |
| `patram_guard/image_quality.py` | Pure-NumPy Laplacian blur, contrast, exposure & clipping gate |
| `patram_guard/validators.py` | Deterministic GST/line-item/date/GSTIN checks & cross-view agreement |
| `patram_guard/backends.py` | `PatramHFBackend`, `PatramOpenAIBackend` (vLLM), `OfflineSmokeBackend` |
| `patram_guard/pipeline.py` | End-to-end `PatramGuardPipeline` selective router |
| `patram_guard/metrics.py` | Selective Accuracy, Silent Error Rate, Error Catch Recall, **AURC**, **ECE** |
| `patram_guard/report.py` | Generates `eval_report.json`, `eval_report.md`, and `eval_report.html` (SVG curve) |
| `scripts/generate_synthetic_dataset.py` | Builds **40 synthetic invoices** across **8 stress conditions** (zero real PII) |
| `notebooks/run_patram_guard_colab.ipynb` | One-click Colab/Kaggle T4 GPU runner for real `bharatgenai/Patram1.5-7B` |
| `tests/test_pipeline.py` | Automated `pytest` suite |
| `WRITEUP.md` | ≤2-page submission write-up template (plug in real GPU numbers) |
| `DEMO_SCRIPT.md` | 2m45s demo video walkthrough script |

---

## Quickstart

### 1. Local CPU Verification (No GPU needed)
```bash
pip install -r requirements.txt
python scripts/generate_synthetic_dataset.py
pytest -q
python evaluate.py --backend offline_smoke --out-dir results_smoke
```
Open `results_smoke/eval_report.html` to inspect the SVG Risk-Coverage curve and per-document verdicts.

### 2. Real Patram 1.5 (7B) Evaluation on GPU (Colab / Kaggle / Local CUDA)
```bash
pip install torch transformers accelerate bitsandbytes
python evaluate.py --backend patram_hf --load-in-4bit --out-dir results_real_patram15
```
Or via **vLLM**:
```bash
vllm serve bharatgenai/Patram1.5-7B --trust-remote-code
python evaluate.py --backend patram_openai --base-url http://localhost:8000/v1 --out-dir results_real_patram15
```

---

## Synthetic Benchmark Conditions (Zero Real PII)

All 40 documents use fictional vendor names, fake addresses, and synthetic GSTIN-shaped IDs across 8 conditions (5 docs each):
1. `clean` — crisp digital tax invoice
2. `blur` — out-of-focus Gaussian blur (`radius=3.2`)
3. `low_contrast` — faded thermal/photocopy scan (`contrast=0.26`)
4. `skew_rotate` — crooked mobile photo (`±6.5°–9.5°`)
5. `stamp_occluded` — red `PAID` stamp overlapping the Grand Total box
6. `missing_field` — blank invoice number (tests true abstention)
7. `arithmetic_tampered` — printed total deliberately differs from `subtotal + CGST + SGST` by `₹500`
8. `noisy_compressed` — Gaussian noise + heavy JPEG recompression (`quality=28`)

---

## Submission Checklist (Before Dec 28, 2026)

- [ ] Run `notebooks/run_patram_guard_colab.ipynb` on a T4 GPU to generate **real** `results_real_patram15/`
- [ ] Replace `[FILL FROM REAL GPU RUN]` placeholders in `WRITEUP.md` with actual metrics & failure analysis
- [ ] Push repository publicly to GitHub (`https://github.com/Rahul03ll/patram-zero-silent-errors`)
- [ ] Record ≤3-minute demo following `DEMO_SCRIPT.md`
- [ ] Submit repo link, real eval evidence, ≤2-page PDF/MD write-up, and demo video on HackerEarth
