"""ONE-SCRIPT reproducible evaluation runner for Patram Innovision Track 3 (Zero Silent Errors).

Examples:
  # 1. Real Hugging Face Patram 1.5 (7B) on Colab/Kaggle/GPU:
  python evaluate.py --backend patram_hf --load-in-4bit

  # 2. Real vLLM OpenAI-compatible Patram 1.5 endpoint:
  python evaluate.py --backend patram_openai --base-url http://localhost:8000/v1

  # 3. CPU-only pipeline smoke test (NOT real model benchmark scores!):
  python evaluate.py --backend offline_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from patram_guard.backends import OfflineSmokeBackend, PatramHFBackend, PatramOpenAIBackend
from patram_guard.metrics import evaluate_predictions
from patram_guard.pipeline import PatramGuardPipeline
from patram_guard.report import write_reports
from scripts.generate_synthetic_dataset import generate_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Patram Guard Track 3 reproducible evaluator")
    p.add_argument(
        "--backend",
        choices=["patram_hf", "patram_openai", "offline_smoke"],
        default="patram_hf",
        help="Model backend to evaluate",
    )
    p.add_argument("--model-id", default="bharatgenai/Patram1.5-7B")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit quantization for 16GB T4 GPUs")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM OpenAI base URL")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--limit", type=int, default=0, help="Optional cap on docs evaluated (0 = all)")
    p.add_argument("--accept-threshold", type=float, default=0.78)
    p.add_argument("--abstain-threshold", type=float, default=0.45)
    p.add_argument("--always-second-pass", action="store_true")
    p.add_argument("--regenerate", action="store_true", help="Regenerate synthetic dataset first")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.data_dir / "manifest.json"
    if args.regenerate or not manifest_path.exists():
        generate_dataset(args.data_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        manifest = manifest[: args.limit]
    manifest_by_id = {m["doc_id"]: m for m in manifest}

    if args.backend == "patram_hf":
        backend = PatramHFBackend(model_id=args.model_id, load_in_4bit=args.load_in_4bit)
    elif args.backend == "patram_openai":
        backend = PatramOpenAIBackend(base_url=args.base_url, model=args.model_id, api_key=args.api_key)
    else:
        backend = OfflineSmokeBackend()
        print("\n[!] WARNING: Running OFFLINE SMOKE TEST backend — outputs verify code only, NOT Patram 1.5 accuracy.\n")

    pipeline = PatramGuardPipeline(
        backend=backend,
        accept_threshold=args.accept_threshold,
        abstain_threshold=args.abstain_threshold,
        always_verify_second_pass=args.always_second_pass,
    )

    verdicts = []
    for idx, entry in enumerate(manifest, start=1):
        img_path = args.data_dir / entry["image_path"]
        img = Image.open(img_path)
        meta = {
            "corruption": entry["condition"],
            "ground_truth": entry["ground_truth"],
            "printed_values": entry["printed_values"],
        }
        v = pipeline.run(doc_id=entry["doc_id"], image=img, corruption=entry["condition"], doc_meta=meta)
        verdicts.append(v)
        print(
            f"[{idx:02d}/{len(manifest):02d}] {v.doc_id:<30} "
            f"Q={v.image_quality.quality_score:.2f} conf={v.doc_confidence:.2f} -> {v.doc_decision.value}"
        )

    summary = evaluate_predictions(verdicts, manifest_by_id)
    paths = write_reports(summary, verdicts, args.out_dir, is_real_model=backend.is_real_model)

    b = summary["baseline"]
    g = summary["patram_guard"]
    print("\n=== SUMMARY ===")
    print(f"Mode              : {'REAL PATRAM 1.5' if backend.is_real_model else 'OFFLINE SMOKE TEST ONLY'}")
    print(f"Docs              : {summary['n_docs']}")
    print(f"Baseline SilentErr: {b['silent_errors']} ({b['silent_error_rate']*100:.1f}%) | SelAcc={b['selective_accuracy']*100:.1f}%")
    print(f"Guard SilentErr   : {g['silent_errors']} ({g['silent_error_rate']*100:.1f}%) | SelAcc={g['selective_accuracy']*100:.1f}% | Cov={g['coverage']*100:.1f}%")
    print(f"SilentErr Reduct. : {g['silent_error_reduction']*100:.1f}% | ErrorCatchRecall={g['error_catch_recall']*100:.1f}%")
    print(f"AURC / ECE        : {g['aurc']:.4f} / {g['ece']:.4f} | 2ndPass={g['second_pass_rate']*100:.1f}%")
    print(f"Reports written   : {paths['md']} | {paths['html']} | {paths['json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
