"""Generate 40 synthetic Indian GST-style tax invoices across 8 stress conditions.

ZERO real PII: All company names, addresses, invoice numbers, and GSTIN-shaped IDs
are synthetically generated exclusively for Patram Innovision Track 3 benchmarking.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "synthetic"

SYNTHETIC_VENDORS = [
    ("Kaveri Precision Tools Pvt Ltd", "27AABCK1234F1Z5", "Pune, Maharashtra"),
    ("Deccan Cloud Systems LLP", "29AADCD5678G1Z2", "Bengaluru, Karnataka"),
    ("Narmada Office Supplies", "23ABEFN9012H1Z8", "Indore, Madhya Pradesh"),
    ("Hooghly Packaging Works", "19AACCH3456J1Z4", "Kolkata, West Bengal"),
    ("Aravalli Lab Instruments", "08AADCA7890K1Z1", "Jaipur, Rajasthan"),
    ("Mahanadi Steel Traders", "22AABCM4321L1Z9", "Raipur, Chhattisgarh"),
    ("Godavari Solar Components", "36AABCG8765M1Z3", "Hyderabad, Telangana"),
    ("Sabarmati Logistics Co", "24AADCS2468N1Z7", "Ahmedabad, Gujarat"),
]

ITEM_POOL = [
    ("Thermal Paper Rolls (80mm x 50m)", 180.0),
    ("Industrial Barcode Scanner", 2450.0),
    ("A4 Laser Print Ream (75 GSM)", 295.0),
    ("USB-C Docking Hub (7-in-1)", 1850.0),
    ("Corrugated Shipping Box (Pack 25)", 640.0),
    ("SSD NVMe 1TB Module", 4950.0),
    ("Safety Gloves Nitrile (Box 100)", 420.0),
    ("Annual Calibration Service", 3200.0),
]

CONDITIONS = [
    "clean",
    "blur",
    "low_contrast",
    "skew_rotate",
    "stamp_occluded",
    "missing_field",
    "arithmetic_tampered",
    "noisy_compressed",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _render_invoice_image(
    printed: Dict[str, Any],
    vendor_addr: str,
    condition: str,
    rng: random.Random,
) -> Image.Image:
    w, h = 900, 1180
    img = Image.new("RGB", (w, h), (252, 252, 250))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(30, bold=True)
    f_h2 = _load_font(20, bold=True)
    f_body = _load_font(17, bold=False)
    f_small = _load_font(14, bold=False)

    # Header bar
    draw.rectangle([40, 36, w - 40, 110], fill=(22, 46, 81))
    draw.text((62, 54), "TAX INVOICE (SYNTHETIC SAMPLE)", fill=(255, 255, 255), font=f_title)
    draw.text((w - 250, 62), "ORIGINAL FOR RECIPIENT", fill=(203, 213, 225), font=f_small)

    # Vendor & Invoice metadata
    y = 136
    draw.text((52, y), printed["vendor_name"], fill=(15, 23, 42), font=f_h2)
    draw.text((52, y + 30), f"Address: {vendor_addr}", fill=(71, 85, 105), font=f_body)
    draw.text((52, y + 58), f"GSTIN: {printed['vendor_gstin'] or ''}", fill=(15, 23, 42), font=f_body)

    inv_num_str = printed["invoice_number"] if printed["invoice_number"] is not None else ""
    draw.rectangle([520, y - 6, w - 48, y + 92], outline=(148, 163, 184), width=2)
    draw.text((536, y + 6), f"Invoice No: {inv_num_str}", fill=(15, 23, 42), font=f_body)
    draw.text((536, y + 34), f"Invoice Date: {printed['invoice_date']}", fill=(15, 23, 42), font=f_body)
    draw.text((536, y + 62), f"Currency: {printed['currency']}", fill=(71, 85, 105), font=f_body)

    # Line item table header
    ty = 278
    draw.rectangle([48, ty, w - 48, ty + 40], fill=(226, 232, 240))
    draw.text((62, ty + 10), "Description", fill=(15, 23, 42), font=f_h2)
    draw.text((480, ty + 10), "Qty", fill=(15, 23, 42), font=f_h2)
    draw.text((580, ty + 10), "Unit Price", fill=(15, 23, 42), font=f_h2)
    draw.text((705, ty + 10), "Amount (INR)", fill=(15, 23, 42), font=f_h2)

    cy = ty + 48
    for item in printed["line_items"]:
        draw.line([48, cy + 40, w - 48, cy + 40], fill=(226, 232, 240), width=1)
        draw.text((62, cy + 8), item["description"], fill=(30, 41, 59), font=f_body)
        draw.text((486, cy + 8), f"{int(item['qty'])}", fill=(30, 41, 59), font=f_body)
        draw.text((584, cy + 8), f"{item['unit_price']:.2f}", fill=(30, 41, 59), font=f_body)
        draw.text((710, cy + 8), f"{item['amount']:.2f}", fill=(15, 23, 42), font=f_body)
        cy += 50

    # Totals block
    by = max(cy + 40, 620)
    draw.rectangle([490, by, w - 48, by + 210], outline=(100, 116, 139), width=2)
    totals_rows = [
        ("Subtotal", f"INR {printed['subtotal']:.2f}"),
        ("CGST (9%)", f"INR {printed['cgst_amount']:.2f}"),
        ("SGST (9%)", f"INR {printed['sgst_amount']:.2f}"),
    ]
    ry = by + 18
    for label, val in totals_rows:
        draw.text((512, ry), label, fill=(51, 65, 85), font=f_body)
        draw.text((690, ry), val, fill=(15, 23, 42), font=f_body)
        ry += 38

    draw.rectangle([492, by + 142, w - 50, by + 208], fill=(241, 245, 249))
    draw.text((512, by + 162), "GRAND TOTAL", fill=(15, 23, 42), font=f_h2)
    draw.text((685, by + 162), f"INR {printed['total_amount']:.2f}", fill=(15, 23, 42), font=f_h2)

    # Watermark disclaimer
    draw.text(
        (52, h - 70),
        "SYNTHETIC BENCHMARK DOCUMENT — NO REAL ENTITY, GSTIN, PAN, OR BANK DATA.",
        fill=(148, 163, 184),
        font=f_small,
    )

    # Apply realistic document degradations
    if condition == "blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=3.2))
    elif condition == "low_contrast":
        img = ImageEnhance.Contrast(img).enhance(0.26)
        img = ImageEnhance.Brightness(img).enhance(1.12)
    elif condition == "skew_rotate":
        angle = rng.choice([-8.5, -6.5, 7.0, 9.5])
        img = img.rotate(angle, expand=False, fillcolor=(230, 232, 235))
    elif condition == "stamp_occluded":
        stamp = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(stamp)
        # Stamp overlapping the Grand Total box to simulate real-world ink occlusion
        sd.rectangle([620, by + 132, 840, by + 216], fill=(185, 28, 28, 175), outline=(127, 29, 29, 230), width=5)
        sd.text((658, by + 154), "PAID", fill=(255, 255, 255, 240), font=_load_font(42, bold=True))
        stamp = stamp.rotate(14, center=(730, by + 174))
        img = Image.alpha_composite(img.convert("RGBA"), stamp).convert("RGB")
    elif condition == "noisy_compressed":
        arr = np.asarray(img, dtype=np.int16)
        np_rng = np.random.default_rng(rng.randint(0, 999999))
        noise = np_rng.normal(0, 22, size=arr.shape).astype(np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        # Light blur to emulate cheap WhatsApp/mobile recompression
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    return img


def generate_dataset(out_dir: Path = OUT_DIR, per_condition: int = 5, seed: int = 2026) -> Path:
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    doc_idx = 0
    for condition in CONDITIONS:
        for j in range(per_condition):
            doc_idx += 1
            vendor_name, gstin, addr = SYNTHETIC_VENDORS[(doc_idx - 1) % len(SYNTHETIC_VENDORS)]
            n_items = rng.randint(2, 4)
            chosen = rng.sample(ITEM_POOL, k=n_items)
            line_items = []
            subtotal = 0.0
            for desc, price in chosen:
                qty = rng.randint(1, 5)
                amt = round(qty * price, 2)
                subtotal += amt
                line_items.append({"description": desc, "qty": float(qty), "unit_price": price, "amount": amt})

            subtotal = round(subtotal, 2)
            cgst = round(subtotal * 0.09, 2)
            sgst = round(subtotal * 0.09, 2)
            total = round(subtotal + cgst + sgst, 2)
            month = rng.randint(1, 11)
            day = rng.randint(1, 28)

            gt: Dict[str, Any] = {
                "invoice_number": f"SYN-2026-{doc_idx:03d}",
                "invoice_date": f"2026-{month:02d}-{day:02d}",
                "vendor_name": vendor_name,
                "vendor_gstin": gstin,
                "currency": "INR",
                "subtotal": subtotal,
                "cgst_amount": cgst,
                "sgst_amount": sgst,
                "igst_amount": 0.0,
                "total_amount": total,
                "line_items": line_items,
            }

            printed = json.loads(json.dumps(gt))
            if condition == "missing_field":
                # Truly absent on document -> model MUST abstain (return null)
                gt["invoice_number"] = None
                printed["invoice_number"] = None
            elif condition == "arithmetic_tampered":
                # Printed total intentionally mismatches line_items + GST by ₹500
                printed["total_amount"] = round(total + 500.0, 2)

            doc_id = f"doc_{doc_idx:02d}_{condition}"
            img = _render_invoice_image(printed, addr, condition, rng)
            ext = "jpg" if condition == "noisy_compressed" else "png"
            img_path = images_dir / f"{doc_id}.{ext}"
            if ext == "jpg":
                img.save(img_path, format="JPEG", quality=28)
            else:
                img.save(img_path, format="PNG")

            manifest.append(
                {
                    "doc_id": doc_id,
                    "condition": condition,
                    "image_path": str(img_path.relative_to(out_dir)).replace("\\", "/"),
                    "ground_truth": gt,
                    "printed_values": printed,
                }
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} synthetic documents in {out_dir}")
    return manifest_path


if __name__ == "__main__":
    generate_dataset()
