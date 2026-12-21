"""Pluggable extraction backends for Patram Guard.

- PatramHFBackend: Real Hugging Face `bharatgenai/Patram1.5-7B` with token probabilities.
- PatramOpenAIBackend: Real vLLM OpenAI-compatible server serving Patram 1.5 with logprobs.
- OfflineSmokeBackend: CPU-only deterministic smoke-test fixture (NEVER for benchmark claims).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from PIL import Image

from .schemas import CRITICAL_FIELDS, ExtractionOutput, InvoiceExtraction

EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise Indian GST invoice extraction engine. "
    "Return ONLY valid JSON matching this schema. "
    "CRITICAL: If any field is blank, unreadable, blurred, occluded, or missing, "
    "set it to null — NEVER guess or hallucinate a value. "
    "Schema: "
    '{"invoice_number": str|null, "invoice_date": "YYYY-MM-DD"|null, '
    '"vendor_name": str|null, "vendor_gstin": str|null, "currency": "INR", '
    '"subtotal": number|null, "cgst_amount": number|null, "sgst_amount": number|null, '
    '"igst_amount": number|null, "total_amount": number|null, '
    '"line_items": [{"description": str, "qty": number|null, "unit_price": number|null, "amount": number|null}]}'
)

CONSISTENCY_PROMPT = (
    "Re-read the document carefully from top to bottom and independently verify every number, "
    "date, invoice ID, and GSTIN. If any character is unclear or occluded, output null. "
    "Return ONLY valid JSON matching the same invoice schema."
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_extraction_json(raw_text: str) -> tuple[InvoiceExtraction, bool, bool]:
    """Parse model JSON text cleanly; detect raw abstention and malformed output."""
    stripped = raw_text.strip()
    if stripped.lower() in {"i don't know", "abstain", "unreadable", "cannot read"}:
        return InvoiceExtraction(), True, True

    candidate = stripped
    fence = JSON_FENCE_RE.search(stripped)
    if fence:
        candidate = fence.group(1).strip()
    else:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = stripped[start : end + 1]

    try:
        data = json.loads(candidate)
        if not isinstance(data, dict):
            return InvoiceExtraction(), False, False
        ext = InvoiceExtraction.model_validate(data)
        abstained = all(getattr(ext, f) is None for f in ("invoice_number", "total_amount", "vendor_gstin"))
        return ext, True, abstained
    except Exception:
        return InvoiceExtraction(), False, False


def estimate_field_probs_from_tokens(
    tokens: List[str],
    probs: List[float],
) -> Dict[str, float]:
    """Attribute token probabilities heuristically to JSON field spans."""
    if not tokens or not probs or len(tokens) != len(probs):
        return {}
    full = "".join(tokens)
    # Build character -> token index map
    char_probs: List[float] = []
    for tok, p in zip(tokens, probs):
        char_probs.extend([p] * len(tok))

    result: Dict[str, float] = {}
    for fname in CRITICAL_FIELDS:
        # Match `"field_name": <value>` span
        pat = re.compile(rf'"{re.escape(fname)}"\s*:\s*("([^"\\]|\\.)*"|[^,\}}\]\n]+)')
        m = pat.search(full)
        if m:
            s, e = m.start(1), m.end(1)
            span_probs = char_probs[s:e]
            if span_probs:
                # Geometric-ish penalty via blend of mean and min
                mean_p = sum(span_probs) / len(span_probs)
                min_p = min(span_probs)
                result[fname] = round(0.55 * mean_p + 0.45 * min_p, 4)
    return result


class ExtractionBackend(ABC):
    name: str = "base"
    is_real_model: bool = False

    @abstractmethod
    def extract(self, image: Image.Image, prompt: str = EXTRACTION_SYSTEM_PROMPT, doc_meta: Optional[Dict[str, Any]] = None) -> ExtractionOutput:
        raise NotImplementedError


class PatramHFBackend(ExtractionBackend):
    """Real local/Colab GPU backend for `bharatgenai/Patram1.5-7B`."""

    name = "patram-1.5-7b-hf"
    is_real_model = True

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        load_in_4bit: bool = False,
        max_new_tokens: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

        # Prefer float16 on T4/older GPUs (no native bf16 tensor cores); bf16 on Ampere+
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            compute_dtype = torch.float32

        kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["dtype"] = compute_dtype

        try:
            self.model = AutoVLM.from_pretrained(model_id, **kwargs)
        except TypeError:
            # Older transformers 4.x uses torch_dtype instead of dtype
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            self.model = AutoVLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

    def extract(
        self,
        image: Image.Image,
        prompt: str = EXTRACTION_SYSTEM_PROMPT,
        doc_meta: Optional[Dict[str, Any]] = None,
    ) -> ExtractionOutput:
        import torch

        t0 = time.perf_counter()
        rgb = image.convert("RGB")

        # Use chat template format expected by AutoModelForImageTextToText VLMs (e.g., Patram 1.5)
        if hasattr(self.processor, "apply_chat_template"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except Exception:
                rendered = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                inputs = self.processor(text=rendered, images=rgb, return_tensors="pt")
        else:
            inputs = self.processor(text=prompt, images=rgb, return_tensors="pt")

        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        out_ids = gen.sequences[0, prompt_len:]
        raw_text = self.processor.decode(out_ids, skip_special_tokens=True)

        # Compute real per-token probabilities from greedy logits
        tokens: List[str] = []
        probs: List[float] = []
        if gen.scores:
            for tid, step_logits in zip(out_ids.tolist(), gen.scores):
                log_p = torch.log_softmax(step_logits[0].float(), dim=-1)
                p = float(math.exp(max(log_p[tid].item(), -30.0)))
                probs.append(p)
                tokens.append(self.processor.decode([tid], skip_special_tokens=False))

        ext, parse_ok, abstained = parse_extraction_json(raw_text)
        field_probs = estimate_field_probs_from_tokens(tokens, probs)
        mean_p = float(sum(probs) / len(probs)) if probs else 0.0
        min_p = float(min(probs)) if probs else 0.0

        return ExtractionOutput(
            raw_text=raw_text,
            extraction=ext,
            field_token_probs=field_probs,
            mean_token_prob=round(mean_p, 4),
            min_token_prob=round(min_p, 4),
            parse_ok=parse_ok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            abstained_raw=abstained,
        )


class PatramOpenAIBackend(ExtractionBackend):
    """Real vLLM OpenAI-compatible backend: `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`."""

    name = "patram-1.5-7b-vllm"
    is_real_model = True

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "bharatgenai/Patram1.5-7B",
        api_key: str = "EMPTY",
        max_tokens: int = 1024,
        timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout

    def extract(
        self,
        image: Image.Image,
        prompt: str = EXTRACTION_SYSTEM_PROMPT,
        doc_meta: Optional[Dict[str, Any]] = None,
    ) -> ExtractionOutput:
        import httpx

        t0 = time.perf_counter()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()

        choice = body["choices"][0]
        raw_text = choice["message"]["content"]
        tokens: List[str] = []
        probs: List[float] = []
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        for entry in lp_content:
            tokens.append(entry.get("token", ""))
            probs.append(float(math.exp(max(entry.get("logprob", -10.0), -30.0))))

        ext, parse_ok, abstained = parse_extraction_json(raw_text)
        field_probs = estimate_field_probs_from_tokens(tokens, probs)
        mean_p = float(sum(probs) / len(probs)) if probs else 0.0
        min_p = float(min(probs)) if probs else 0.0

        return ExtractionOutput(
            raw_text=raw_text,
            extraction=ext,
            field_token_probs=field_probs,
            mean_token_prob=round(mean_p, 4),
            min_token_prob=round(min_p, 4),
            parse_ok=parse_ok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            abstained_raw=abstained,
        )


class OfflineSmokeBackend(ExtractionBackend):
    """DETERMINISTIC CPU SMOKE-TEST BACKEND ONLY.

    Simulates realistic VLM failure modes (blur misreads, stamp hallucinations,
    missed abstentions, and faithful reading of tampered printed totals) purely
    to verify the Patram Guard pipeline, validators, metrics, and reporting code
    when no GPU is available. NEVER report outputs from this backend as real
    Patram 1.5 benchmark results.
    """

    name = "offline-smoke-TEST-ONLY"
    is_real_model = False

    def extract(
        self,
        image: Image.Image,
        prompt: str = EXTRACTION_SYSTEM_PROMPT,
        doc_meta: Optional[Dict[str, Any]] = None,
    ) -> ExtractionOutput:
        if not doc_meta or "ground_truth" not in doc_meta:
            raise ValueError("OfflineSmokeBackend requires doc_meta['ground_truth'] from synthetic manifest.")

        is_second_pass = prompt == CONSISTENCY_PROMPT
        corruption = doc_meta.get("corruption", "clean")
        gt = dict(doc_meta["ground_truth"])
        # For arithmetic_tampered, the printed document total disagrees with line items + GST
        printed = dict(doc_meta.get("printed_values", gt))
        ext = InvoiceExtraction.model_validate(printed)
        base_prob = 0.94

        if corruption == "blur":
            if not is_second_pass and ext.total_amount is not None:
                ext.total_amount = round(ext.total_amount + 100.0, 2)
            elif is_second_pass and ext.total_amount is not None:
                ext.total_amount = round(ext.total_amount + 10.0, 2)
            base_prob = 0.61
        elif corruption == "low_contrast":
            if not is_second_pass and ext.cgst_amount is not None:
                ext.cgst_amount = round(ext.cgst_amount + 18.0, 2)
            base_prob = 0.69
        elif corruption == "skew_rotate":
            base_prob = 0.80
        elif corruption == "stamp_occluded":
            # Raw VLM hallucinates occluded total digit confidently
            if ext.total_amount is not None:
                ext.total_amount = round(ext.total_amount + (250.0 if not is_second_pass else 50.0), 2)
            base_prob = 0.72
        elif corruption == "missing_field":
            # Simulate raw VLM fabricating a missing invoice number on pass 1, null on pass 2
            if not is_second_pass:
                ext.invoice_number = "INV-GUESS-000"
            else:
                ext.invoice_number = None
            base_prob = 0.54
        elif corruption == "noisy_compressed":
            if not is_second_pass and ext.vendor_gstin:
                # Subtle OCR-style 0/O confusion
                ext.vendor_gstin = ext.vendor_gstin[:-1] + "!"
            base_prob = 0.66
        elif corruption == "arithmetic_tampered":
            # Printed total is genuinely wrong on page; model reads printed digits faithfully with high prob!
            base_prob = 0.91

        field_probs = {f: base_prob for f in CRITICAL_FIELDS}
        raw = ext.model_dump_json(indent=2)
        return ExtractionOutput(
            raw_text=raw,
            extraction=ext,
            field_token_probs=field_probs,
            mean_token_prob=base_prob,
            min_token_prob=max(0.0, base_prob - 0.08),
            parse_ok=True,
            latency_ms=4.0,
            abstained_raw=False,
        )
