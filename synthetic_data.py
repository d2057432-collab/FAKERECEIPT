"""
synthetic_data.py — Offline Synthetic UPI Receipt Generator for FakeReceipt.

Generates 6 local sample receipts in `samples/` covering both genuine-style
receipts (including a WhatsApp-style stripped-EXIF recompressed receipt) and
realistic tampered variants:
  1. 01_genuine_upi_receipt.jpg        — Clean single-save receipt (Low Risk)
  2. 02_genuine_whatsapp_stripped.jpg  — Uniformly re-compressed, no EXIF (Low Risk)
  3. 03_tampered_edited_amount.jpg     — Spliced high-Q amount patch on low-Q base
  4. 04_tampered_shifted_text.jpg      — Shifted baseline, font-size jump, ink & amount mismatch
  5. 05_tampered_metadata_rules.png    — Editor software chunk + impossible timestamp + dummy UTR
  6. 06_tampered_double_jpeg_splice.jpg— Double-JPEG receipt with pasted UTR/payee box

Also writes `samples/manifest.json` describing each sample and its ground-truth
text fields (transparently used only as an offline fallback when Tesseract is missing).

Run directly:
    python synthetic_data.py
"""

from __future__ import annotations

import io
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
WIDTH, HEIGHT = 720, 1280


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Find a crisp system font on Windows/Linux with graceful fallback."""
    candidates: list[str] = []
    if mono:
        candidates = [
            r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\courbd.ttf" if bold else r"C:\Windows\Fonts\cour.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    elif bold:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\NirmalaB.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\Nirmala.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]

    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _supports_rupee_symbol(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> bool:
    """Verify whether the font renders U+20B9 (₹) instead of falling back to a missing-glyph box."""
    try:
        # Check mask bbox; a tiny/identical mask against an unmapped char suggests missing glyph
        m_rupee = font.getmask("₹")
        m_bad = font.getmask("\u0378")
        return bytes(m_rupee) != bytes(m_bad) and m_rupee.size[0] > 4
    except Exception:
        return False


def _fmt_currency(amount_str: str, use_rupee: bool) -> str:
    return f"₹{amount_str}" if use_rupee else f"Rs. {amount_str}"


def _draw_rounded_card(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], radius: int = 24, fill="#FFFFFF", outline="#E5E7EB") -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=2)


def _render_base_receipt(
    *,
    app_title: str = "QuickPay UPI",
    accent: str = "#16A34A",
    bg: str = "#F3F6F9",
    status_text: str = "Payment Successful",
    hero_amount: str = "500.00",
    summary_amount: str | None = None,
    payee_name: str = "Arjun Electronics",
    upi_handle: str = "arjunelectronics@okaxis",
    utr: str = "635291048275",
    date_time_str: str | None = None,
    sender_bank: str = "State Bank of India •••• 4821",
    note_text: str = "Lab components",
    custom_amount_drawer=None,
) -> tuple[Image.Image, bool]:
    """Render a clean, realistic mobile UPI receipt screenshot."""
    if date_time_str is None:
        dt = datetime.now() - timedelta(hours=2, minutes=15)
        date_time_str = dt.strftime("%d %b %Y, %I:%M %p")
    if summary_amount is None:
        summary_amount = hero_amount

    img = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(22, bold=False)
    f_small = _load_font(19, bold=False)
    f_label = _load_font(20, bold=False)
    f_val = _load_font(22, bold=True)
    f_hero = _load_font(72, bold=True)
    f_mono = _load_font(22, bold=True, mono=True)
    use_rupee = _supports_rupee_symbol(f_hero)

    # Top Android-style status bar
    draw.rectangle((0, 0, WIDTH, 48), fill="#0F172A")
    draw.text((28, 12), "11:42", font=f_small, fill="#FFFFFF")
    draw.text((WIDTH - 155, 12), "5G   84%", font=f_small, fill="#FFFFFF")

    # App header strip
    draw.rectangle((0, 48, WIDTH, 128), fill="#FFFFFF")
    draw.line((0, 128, WIDTH, 128), fill="#E2E8F0", width=2)
    draw.ellipse((28, 66, 72, 110), fill=accent)
    draw.text((41, 71), "U", font=f_title, fill="#FFFFFF")
    draw.text((88, 70), app_title, font=f_title, fill="#0F172A")
    draw.text((WIDTH - 150, 74), "UPI Receipt", font=f_small, fill="#64748B")

    # Main success card
    _draw_rounded_card(draw, (32, 160, WIDTH - 32, 540), radius=28, fill="#FFFFFF", outline="#E2E8F0")

    # Checkmark circle
    cx, cy, r = WIDTH // 2, 232, 42
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=accent)
    draw.line((cx - 18, cy + 2, cx - 5, cy + 16), fill="#FFFFFF", width=7)
    draw.line((cx - 5, cy + 16, cx + 20, cy - 14), fill="#FFFFFF", width=7)

    # Status heading
    sb = draw.textbbox((0, 0), status_text, font=f_title)
    draw.text(((WIDTH - (sb[2] - sb[0])) // 2, 294), status_text, font=f_title, fill="#0F172A")

    # Hero amount (customizable for shifted-text tamper demo)
    if custom_amount_drawer is not None:
        custom_amount_drawer(img, draw, f_hero, use_rupee)
    else:
        amt_label = _fmt_currency(hero_amount, use_rupee)
        ab = draw.textbbox((0, 0), amt_label, font=f_hero)
        draw.text(((WIDTH - (ab[2] - ab[0])) // 2, 344), amt_label, font=f_hero, fill="#0F172A")

    # Timestamp pill
    tb = draw.textbbox((0, 0), date_time_str, font=f_sub)
    draw.text(((WIDTH - (tb[2] - tb[0])) // 2, 456), date_time_str, font=f_sub, fill="#475569")

    # Details card
    _draw_rounded_card(draw, (32, 572, WIDTH - 32, 1086), radius=28, fill="#FFFFFF", outline="#E2E8F0")
    draw.text((64, 602), "TRANSACTION DETAILS", font=f_small, fill="#64748B")
    draw.line((64, 636, WIDTH - 64, 636), fill="#E2E8F0", width=2)

    rows = [
        ("Paid to", payee_name, f_val, "#0F172A"),
        ("UPI ID", upi_handle, f_sub, "#1E293B"),
        ("Amount Paid", _fmt_currency(summary_amount, use_rupee), f_val, "#0F172A"),
        ("UTR / Ref No.", utr, f_mono, "#0F172A"),
        ("Debited from", sender_bank, f_sub, "#334155"),
        ("Note", note_text, f_sub, "#334155"),
    ]
    y = 662
    for label, value, vfont, vcolor in rows:
        draw.text((64, y), label, font=f_label, fill="#64748B")
        draw.text((64, y + 28), value, font=vfont, fill=vcolor)
        y += 70
        if y < 1050:
            draw.line((64, y - 10, WIDTH - 64, y - 10), fill="#F1F5F9", width=1)

    # Footer / authenticity bar
    _draw_rounded_card(draw, (32, 1118, WIDTH - 32, 1218), radius=22, fill="#EEF2FF", outline="#C7D2FE")
    footer_1 = "Synthetic Demo Sample — FakeReceipt Offline Test Set"
    footer_2 = "Secured by NPCI Unified Payments Interface (Simulated)"
    fb1 = draw.textbbox((0, 0), footer_1, font=f_small)
    fb2 = draw.textbbox((0, 0), footer_2, font=f_small)
    draw.text(((WIDTH - (fb1[2] - fb1[0])) // 2, 1138), footer_1, font=f_small, fill="#3730A3")
    draw.text(((WIDTH - (fb2[2] - fb2[0])) // 2, 1170), footer_2, font=f_small, fill="#4F46E5")

    return img, use_rupee


def _add_subtle_sensor_grain(img: Image.Image, sigma: float = 1.6, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, sigma, size=arr.shape)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_samples(output_dir: str | Path = SAMPLES_DIR) -> list[dict[str, Any]]:
    """Create all 6 synthetic test receipts and write manifest.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    dt_recent_1 = (now - timedelta(hours=3, minutes=12)).strftime("%d %b %Y, %I:%M %p")
    dt_recent_2 = (now - timedelta(days=1, hours=5)).strftime("%d %b %Y, %I:%M %p")
    dt_recent_3 = (now - timedelta(hours=6, minutes=40)).strftime("%d %b %Y, %I:%M %p")

    manifest: list[dict[str, Any]] = []

    # 1. Genuine single-save receipt
    img1, use_rupee = _render_base_receipt(
        app_title="QuickPay UPI",
        accent="#16A34A",
        hero_amount="500.00",
        payee_name="Campus Book Depot",
        upi_handle="campusbooks@oksbi",
        utr="635291048275",
        date_time_str=dt_recent_1,
        note_text="Semester textbook",
    )
    p1 = out / "01_genuine_upi_receipt.jpg"
    img1.save(p1, format="JPEG", quality=92)
    manifest.append(
        {
            "filename": p1.name,
            "title": "Genuine UPI Receipt",
            "category": "genuine",
            "expected_band": "Low",
            "description": "Clean single-save receipt with aligned text, valid 12-digit UTR, valid UPI handle, and recent timestamp.",
            "demo_sidecar_fields": {
                "amount": "500.00",
                "all_amounts": [{"raw": "₹500.00", "value": 500.0}],
                "payee": "Campus Book Depot",
                "date_time": dt_recent_1,
                "upi_handle": "campusbooks@oksbi",
                "utr": "635291048275",
                "status": "Payment Successful",
            },
        }
    )

    # 2. Genuine receipt re-compressed uniformly like WhatsApp (NO EXIF metadata!)
    img2, _ = _render_base_receipt(
        app_title="BharatPay Lite",
        accent="#2563EB",
        bg="#F1F5F9",
        hero_amount="1,250.00",
        payee_name="Metro Fresh Groceries",
        upi_handle="metrofresh@okhdfcbank",
        utr="635184920311",
        date_time_str=dt_recent_2,
        sender_bank="HDFC Bank •••• 9104",
        note_text="Weekly supplies",
    )
    # Uniform single-pass messaging-app resize/recompression, zero EXIF
    img2_wa = _jpeg_roundtrip(img2, quality=72)
    p2 = out / "02_genuine_whatsapp_stripped.jpg"
    img2_wa.save(p2, format="JPEG", quality=74)
    manifest.append(
        {
            "filename": p2.name,
            "title": "Genuine (WhatsApp Recompressed)",
            "category": "genuine",
            "expected_band": "Low",
            "description": "Uniformly compressed with zero EXIF metadata. Tests that missing EXIF is treated as NEUTRAL (no false positive).",
            "demo_sidecar_fields": {
                "amount": "1,250.00",
                "all_amounts": [{"raw": "₹1,250.00", "value": 1250.0}],
                "payee": "Metro Fresh Groceries",
                "date_time": dt_recent_2,
                "upi_handle": "metrofresh@okhdfcbank",
                "utr": "635184920311",
                "status": "Payment Successful",
            },
        }
    )

    # 3. Tampered: Edited Amount via spliced patch (different JPEG quality + slight tint + grain)
    img3_orig, _ = _render_base_receipt(
        app_title="QuickPay UPI",
        accent="#16A34A",
        hero_amount="500.00",
        summary_amount="500.00",
        payee_name="Arjun Electronics",
        upi_handle="arjunelectronics@okaxis",
        utr="635291048299",
        date_time_str=dt_recent_3,
        note_text="USB-C adapter",
    )
    # Base receipt compressed heavily (like a forwarded screenshot)
    img3 = _jpeg_roundtrip(img3_orig, quality=58)
    # Slight blur on base to simulate real forwarded image before attacker edits it
    img3 = img3.filter(ImageFilter.GaussianBlur(radius=0.35))

    # Build a freshly rendered sharp patch reading ₹5,000.00 with subtle noise/bg mismatch
    patch_w, patch_h = 460, 110
    patch = Image.new("RGB", (patch_w, patch_h), "#FDFDFD")
    pd = ImageDraw.Draw(patch)
    f_hero_bold = _load_font(76, bold=True)
    fake_amt = _fmt_currency("5,000.00", use_rupee)
    fb = pd.textbbox((0, 0), fake_amt, font=f_hero_bold)
    pd.text(((patch_w - (fb[2] - fb[0])) // 2, 10), fake_amt, font=f_hero_bold, fill="#000000")
    # Inject crisp high-frequency grain ONLY inside the edited patch
    patch = _add_subtle_sensor_grain(patch, sigma=6.5, seed=7)
    patch = _jpeg_roundtrip(patch, quality=99)

    img3.paste(patch, ((WIDTH - patch_w) // 2, 336))

    # Also splice the summary amount row so both mismatch against base compression
    spatch = Image.new("RGB", (260, 46), "#FCFCFC")
    spd = ImageDraw.Draw(spatch)
    f_val_patch = _load_font(23, bold=True)
    spd.text((0, 6), _fmt_currency("5,000.00", use_rupee), font=f_val_patch, fill="#000000")
    spatch = _add_subtle_sensor_grain(spatch, sigma=5.8, seed=13)
    img3.paste(spatch, (62, 824))

    p3 = out / "03_tampered_edited_amount.jpg"
    img3.save(p3, format="JPEG", quality=98)
    manifest.append(
        {
            "filename": p3.name,
            "title": "Tampered: Edited Amount Patch",
            "category": "tampered",
            "expected_band": "High",
            "description": "Amount altered from ₹500 to ₹5,000 by pasting sharp high-quality patches onto a low-quality screenshot.",
            "demo_sidecar_fields": {
                "amount": "5,000.00",
                "all_amounts": [{"raw": "₹5,000.00", "value": 5000.0}],
                "payee": "Arjun Electronics",
                "date_time": dt_recent_3,
                "upi_handle": "arjunelectronics@okaxis",
                "utr": "635291048299",
                "status": "Payment Successful",
            },
        }
    )

    # 4. Tampered: Shifted baseline, font-size jump, ink mismatch + internal amount conflict
    def _draw_shifted_amount(canvas: Image.Image, draw: ImageDraw.ImageDraw, f_hero, rupee_ok: bool) -> None:
        prefix = "₹" if rupee_ok else "Rs. "
        f_bigger = _load_font(94, bold=True)
        # Normal-sized prefix & tail, shifted oversized "5" pasted with pure black ink
        start_x = 188 if rupee_ok else 142
        draw.text((start_x, 352), prefix, font=f_hero, fill="#26303F")
        pw = draw.textbbox((0, 0), prefix, font=f_hero)[2]
        # Oversized & vertically dropped '5'
        draw.text((start_x + pw + 4, 326), "5", font=f_bigger, fill="#000000")
        sw = draw.textbbox((0, 0), "5", font=f_bigger)[2]
        # Remaining digits with baseline jitter
        draw.text((start_x + pw + sw + 2, 356), ",000.00", font=f_hero, fill="#26303F")

    img4, _ = _render_base_receipt(
        app_title="QuickPay UPI",
        accent="#16A34A",
        hero_amount="5,000.00",
        summary_amount="500.00",  # Attacker forgot to update summary amount!
        payee_name="City Cafe & Bakery",
        upi_handle="citycafe@ybl",
        utr="635291048302",
        date_time_str=dt_recent_1,
        note_text="Dinner order",
        custom_amount_drawer=_draw_shifted_amount,
    )
    p4 = out / "04_tampered_shifted_text.jpg"
    img4.save(p4, format="JPEG", quality=92)
    manifest.append(
        {
            "filename": p4.name,
            "title": "Tampered: Shifted Text & Mismatch",
            "category": "tampered",
            "expected_band": "High",
            "description": "Oversized shifted digit '5' with mismatched ink darkness, plus header ₹5,000 vs summary ₹500 conflict.",
            "demo_sidecar_fields": {
                "amount": "5,000.00",
                "all_amounts": [
                    {"raw": "₹5,000.00", "value": 5000.0},
                    {"raw": "₹500.00", "value": 500.0},
                ],
                "payee": "City Cafe & Bakery",
                "date_time": dt_recent_1,
                "upi_handle": "citycafe@ybl",
                "utr": "635291048302",
                "status": "Payment Successful",
            },
        }
    )

    # 5. Tampered: Photoshop PNG metadata + impossible future timestamp + dummy UTR + bad handle
    impossible_dt = "2028-02-30 25:61"
    img5, _ = _render_base_receipt(
        app_title="InstantPay UPI",
        accent="#7C3AED",
        hero_amount="9,999.00",
        payee_name="Unknown Express Store",
        upi_handle="fake_store@@invalid",
        utr="123456789012",
        date_time_str=impossible_dt,
        note_text="Urgent order",
    )
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("Software", "Adobe Photoshop 2025 (Windows)")
    png_info.add_text("Author", "FakeReceipt Synthetic Tamper Test")
    p5 = out / "05_tampered_metadata_rules.png"
    img5.save(p5, format="PNG", pnginfo=png_info)
    manifest.append(
        {
            "filename": p5.name,
            "title": "Tampered: Editor Metadata & Bad Rules",
            "category": "tampered",
            "expected_band": "High",
            "description": "Contains Photoshop PNG metadata chunk, impossible date/time (2028-02-30 25:61), sequential UTR, and bad UPI handle.",
            "demo_sidecar_fields": {
                "amount": "9,999.00",
                "all_amounts": [{"raw": "₹9,999.00", "value": 9999.0}],
                "payee": "Unknown Express Store",
                "date_time": impossible_dt,
                "upi_handle": "fake_store@@invalid",
                "utr": "123456789012",
                "status": "Payment Successful",
            },
        }
    )

    # 6. Tampered: Double-JPEG compression with spliced payee & UTR region
    img6_orig, _ = _render_base_receipt(
        app_title="BharatPay Lite",
        accent="#2563EB",
        hero_amount="2,400.00",
        payee_name="Rohan Verma",
        upi_handle="rohan.verma@okicici",
        utr="635291041118",
        date_time_str=dt_recent_2,
        note_text="Hostel rent split",
    )
    # First heavy compression + slight blur
    img6 = _jpeg_roundtrip(img6_orig, quality=52)
    img6 = img6.filter(ImageFilter.GaussianBlur(radius=0.45))
    # Second re-save at moderate quality
    img6 = _jpeg_roundtrip(img6, quality=76)

    # Splice a sharp noisy UTR block pasted from another image
    utr_patch = Image.new("RGB", (410, 80), "#F8FAFC")
    ud = ImageDraw.Draw(utr_patch)
    ud.text((8, 6), "UTR / Ref No.", font=_load_font(20, bold=False), fill="#64748B")
    ud.text((8, 34), "998877665544", font=_load_font(24, bold=True, mono=True), fill="#020617")
    utr_patch = _add_subtle_sensor_grain(utr_patch, sigma=7.2, seed=99)
    utr_patch = _jpeg_roundtrip(utr_patch, quality=99)
    img6.paste(utr_patch, (56, 868))

    # Splice a mismatched payee box
    pay_patch = Image.new("RGB", (400, 74), "#F9FAFB")
    ppd = ImageDraw.Draw(pay_patch)
    ppd.text((8, 6), "Paid to", font=_load_font(20, bold=False), fill="#64748B")
    ppd.text((8, 34), "Prime Gadgets Hub", font=_load_font(23, bold=True), fill="#020617")
    pay_patch = _add_subtle_sensor_grain(pay_patch, sigma=6.8, seed=21)
    img6.paste(pay_patch, (56, 658))

    p6 = out / "06_tampered_double_jpeg_splice.jpg"
    img6.save(p6, format="JPEG", quality=98)
    manifest.append(
        {
            "filename": p6.name,
            "title": "Tampered: Double-JPEG Splice",
            "category": "tampered",
            "expected_band": "High",
            "description": "Double-compressed receipt with freshly pasted sharp payee and UTR blocks causing ELA & noise discontinuities.",
            "demo_sidecar_fields": {
                "amount": "2,400.00",
                "all_amounts": [{"raw": "₹2,400.00", "value": 2400.0}],
                "payee": "Prime Gadgets Hub",
                "date_time": dt_recent_2,
                "upi_handle": "rohan.verma@okicici",
                "utr": "998877665544",
                "status": "Payment Successful",
            },
        }
    )

    # 7. Tampered: Copy-Move Clone Forgery (duplicates a textured badge/amount block inside same receipt)
    img7, _ = _render_base_receipt(
        app_title="QuickPay UPI",
        accent="#16A34A",
        hero_amount="1,500.00",
        payee_name="Apex Stationery",
        upi_handle="apexstationery@okaxis",
        utr="635291047712",
        date_time_str=dt_recent_1,
        note_text="Project binding",
    )
    # Copy the hero amount/checkmark textured region into the lower details area as a rigid clone
    clone_box = (170, 342, 550, 444)
    cloned_patch = img7.crop(clone_box)
    img7.paste(cloned_patch, (170, 932))
    # Also clone the checkmark emblem right next to the cloned strip for strong rigid keypoint cluster
    icon_box = (292, 188, 428, 282)
    img7.paste(img7.crop(icon_box), (538, 608))
    p7 = out / "07_tampered_copy_move_clone.jpg"
    img7.save(p7, format="JPEG", quality=92)
    manifest.append(
        {
            "filename": p7.name,
            "title": "Tampered: Copy-Move Clone",
            "category": "tampered",
            "expected_band": "High",
            "description": "Clones regions from the same receipt to overwrite details. Detected by ORB Copy-Move keypoint vector clustering.",
            "demo_sidecar_fields": {
                "amount": "1,500.00",
                "all_amounts": [{"raw": "₹1,500.00", "value": 1500.0}],
                "payee": "Apex Stationery",
                "date_time": dt_recent_1,
                "upi_handle": "apexstationery@okaxis",
                "utr": "635291047712",
                "status": "Payment Successful",
            },
        }
    )

    # 8. Genuine: Dark-mode UPI receipt (tests dark theme tolerance without false positives)
    img8 = Image.new("RGB", (WIDTH, HEIGHT), "#0B1120")
    d8 = ImageDraw.Draw(img8)
    f_t = _load_font(28, bold=True)
    f_s = _load_font(22, bold=False)
    f_sm = _load_font(19, bold=False)
    f_v = _load_font(22, bold=True)
    f_h = _load_font(72, bold=True)
    f_m = _load_font(22, bold=True, mono=True)
    d8.rectangle((0, 0, WIDTH, 48), fill="#020617")
    d8.text((28, 12), "21:14", font=f_sm, fill="#E2E8F0")
    d8.text((WIDTH - 155, 12), "5G   76%", font=f_sm, fill="#E2E8F0")
    d8.rectangle((0, 48, WIDTH, 128), fill="#0F172A")
    d8.ellipse((28, 66, 72, 110), fill="#10B981")
    d8.text((41, 71), "U", font=f_t, fill="#FFFFFF")
    d8.text((88, 70), "QuickPay Night", font=f_t, fill="#F8FAFC")
    d8.rounded_rectangle((32, 160, WIDTH - 32, 540), radius=28, fill="#111827", outline="#1E293B", width=2)
    d8.ellipse((WIDTH // 2 - 42, 190, WIDTH // 2 + 42, 274), fill="#10B981")
    d8.line((WIDTH // 2 - 18, 234, WIDTH // 2 - 5, 248), fill="#FFFFFF", width=7)
    d8.line((WIDTH // 2 - 5, 248, WIDTH // 2 + 20, 218), fill="#FFFFFF", width=7)
    s_txt = "Payment Successful"
    sb = d8.textbbox((0, 0), s_txt, font=f_t)
    d8.text(((WIDTH - (sb[2] - sb[0])) // 2, 294), s_txt, font=f_t, fill="#F8FAFC")
    a_txt = _fmt_currency("750.00", use_rupee)
    ab = d8.textbbox((0, 0), a_txt, font=f_h)
    d8.text(((WIDTH - (ab[2] - ab[0])) // 2, 344), a_txt, font=f_h, fill="#F8FAFC")
    tb = d8.textbbox((0, 0), dt_recent_3, font=f_s)
    d8.text(((WIDTH - (tb[2] - tb[0])) // 2, 456), dt_recent_3, font=f_s, fill="#94A3B8")
    d8.rounded_rectangle((32, 572, WIDTH - 32, 1086), radius=28, fill="#111827", outline="#1E293B", width=2)
    d8.text((64, 602), "TRANSACTION DETAILS", font=f_sm, fill="#64748B")
    d8.line((64, 636, WIDTH - 64, 636), fill="#1E293B", width=2)
    rows8 = [
        ("Paid to", "Campus Canteen", f_v, "#F8FAFC"),
        ("UPI ID", "campuscanteen@okicici", f_s, "#E2E8F0"),
        ("Amount Paid", _fmt_currency("750.00", use_rupee), f_v, "#F8FAFC"),
        ("UTR / Ref No.", "635291093847", f_m, "#F8FAFC"),
        ("Debited from", "ICICI Bank •••• 3392", f_s, "#CBD5E1"),
        ("Note", "Evening snacks", f_s, "#CBD5E1"),
    ]
    y8 = 662
    for lbl, val, vf, vc in rows8:
        d8.text((64, y8), lbl, font=f_sm, fill="#94A3B8")
        d8.text((64, y8 + 28), val, font=vf, fill=vc)
        y8 += 70
    p8 = out / "08_genuine_darkmode_upi.jpg"
    img8.save(p8, format="JPEG", quality=90)
    manifest.append(
        {
            "filename": p8.name,
            "title": "Genuine (Dark Mode)",
            "category": "genuine",
            "expected_band": "Low",
            "description": "Clean dark-mode receipt. Tests that dark UI backgrounds do not cause false positives.",
            "demo_sidecar_fields": {
                "amount": "750.00",
                "all_amounts": [{"raw": "₹750.00", "value": 750.0}],
                "payee": "Campus Canteen",
                "date_time": dt_recent_3,
                "upi_handle": "campuscanteen@okicici",
                "utr": "635291093847",
                "status": "Payment Successful",
            },
        }
    )

    manifest_path = out / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"generated_at": now.isoformat(), "samples": manifest}, f, indent=2)

    return manifest


def generate_training_corpus(target_dir: str | Path, total_count: int = 96, seed: int = 2026) -> list[dict[str, Any]]:
    """
    Generate a diverse labeled dataset of genuine (label=0) and tampered (label=1)
    receipt images for training the local offline ML classifier in `ml_model.py`.
    Covers varied JPEG qualities, WhatsApp re-compressions, dark mode, crops,
    spliced patches, copy-move clones, shifted text, editor tags, and rule errors.
    """
    rng = np.random.default_rng(seed)
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    records: list[dict[str, Any]] = []

    payees = ["Campus Cafe", "Metro Store", "Sunil Traders", "Prime Books", "City Meds", "Ravi Hardware", "Fresh Mart"]
    handles = ["okaxis", "oksbi", "okhdfcbank", "okicici", "ybl", "paytm", "ibl"]
    accents = ["#16A34A", "#2563EB", "#7C3AED", "#0D9488", "#EA580C"]
    bgs = ["#F3F6F9", "#F1F5F9", "#F8FAFC", "#EFF6FF", "#F0FDF4"]

    half = total_count // 2
    for i in range(half):
        amt = f"{int(rng.integers(50, 9500)):,}.00"
        payee = str(payees[int(rng.integers(0, len(payees)))])
        vpa = f"{payee.lower().replace(' ', '')}{int(rng.integers(1, 99))}@{handles[int(rng.integers(0, len(handles)))]}"
        utr = "".join(str(int(d)) for d in rng.integers(1, 9, size=12))
        dt_str = (now - timedelta(hours=int(rng.integers(1, 96)))).strftime("%d %b %Y, %I:%M %p")
        accent = str(accents[int(rng.integers(0, len(accents)))])
        bg = str(bgs[int(rng.integers(0, len(bgs)))])

        # ── Genuine sample (label=0) ──
        img_g, use_rupee = _render_base_receipt(
            app_title="QuickPay UPI",
            accent=accent,
            bg=bg,
            hero_amount=amt,
            payee_name=payee,
            upi_handle=vpa,
            utr=utr,
            date_time_str=dt_str,
        )
        # Vary realistic compression / WhatsApp forwarding / minor JPEG saves
        mode = i % 4
        if mode == 1:
            img_g = _jpeg_roundtrip(img_g, quality=int(rng.integers(66, 80)))
        elif mode == 2:
            # Uniform recompression + very mild blur (chat app)
            img_g = _jpeg_roundtrip(img_g, quality=int(rng.integers(70, 84)))
        save_q = int(rng.integers(74, 96))
        p_g = out / f"gen_{i:03d}.jpg"
        img_g.save(p_g, format="JPEG", quality=save_q)
        records.append(
            {
                "path": str(p_g),
                "label": 0,
                "kind": "genuine",
                "fields": {
                    "amount": amt,
                    "all_amounts": [{"raw": f"₹{amt}", "value": float(amt.replace(",", ""))}],
                    "payee": payee,
                    "date_time": dt_str,
                    "upi_handle": vpa,
                    "utr": utr,
                    "status": "Payment Successful",
                },
            }
        )

        # ── Tampered sample (label=1) cycling across 5 distinct fraud techniques ──
        tamper_type = i % 5
        fields_t: dict[str, Any] = {
            "amount": amt,
            "all_amounts": [{"raw": f"₹{amt}", "value": float(amt.replace(",", ""))}],
            "payee": payee,
            "date_time": dt_str,
            "upi_handle": vpa,
            "utr": utr,
            "status": "Payment Successful",
        }
        if tamper_type == 0:
            # Spliced high-Q noisy amount patch over compressed base
            img_t, _ = _render_base_receipt(
                app_title="QuickPay UPI", accent=accent, bg=bg, hero_amount=amt,
                payee_name=payee, upi_handle=vpa, utr=utr, date_time_str=dt_str,
            )
            img_t = _jpeg_roundtrip(img_t, quality=int(rng.integers(50, 68)))
            img_t = img_t.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.5))))
            pw, ph = int(rng.integers(320, 470)), int(rng.integers(90, 118))
            patch = Image.new("RGB", (pw, ph), "#FCFCFC")
            pd = ImageDraw.Draw(patch)
            f_p = _load_font(int(rng.integers(66, 78)), bold=True)
            fake_amt = f"{int(rng.integers(2000, 9900)):,}.00"
            ftxt = _fmt_currency(fake_amt, use_rupee)
            fb = pd.textbbox((0, 0), ftxt, font=f_p)
            pd.text(((pw - (fb[2] - fb[0])) // 2, 10), ftxt, font=f_p, fill="#000000")
            patch = _add_subtle_sensor_grain(patch, sigma=float(rng.uniform(4.2, 8.0)), seed=i + 10)
            patch = _jpeg_roundtrip(patch, quality=98)
            img_t.paste(patch, ((WIDTH - pw) // 2, 336))
            p_t = out / f"tmp_{i:03d}_splice.jpg"
            img_t.save(p_t, format="JPEG", quality=97)
        elif tamper_type == 1:
            # Shifted digit + font size/ink jump + internal amount conflict
            def _shift(canvas, draw, fh, r_ok, seed_i=i):
                pref = "₹" if r_ok else "Rs. "
                fb_font = _load_font(int(rng.integers(88, 100)), bold=True)
                sx = 188 if r_ok else 142
                draw.text((sx, 354), pref, font=fh, fill="#2A3446")
                pw_ = draw.textbbox((0, 0), pref, font=fh)[2]
                draw.text((sx + pw_ + 4, 326), str(int(rng.integers(3, 9))), font=fb_font, fill="#000000")
                sw_ = draw.textbbox((0, 0), "5", font=fb_font)[2]
                draw.text((sx + pw_ + sw_ + 2, 358), ",000.00", font=fh, fill="#2A3446")

            img_t, _ = _render_base_receipt(
                app_title="QuickPay UPI", accent=accent, bg=bg, hero_amount="5,000.00",
                summary_amount="500.00", payee_name=payee, upi_handle=vpa, utr=utr,
                date_time_str=dt_str, custom_amount_drawer=_shift,
            )
            fields_t["amount"] = "5,000.00"
            fields_t["all_amounts"] = [{"raw": "₹5,000.00", "value": 5000.0}, {"raw": "₹500.00", "value": 500.0}]
            p_t = out / f"tmp_{i:03d}_shift.jpg"
            img_t.save(p_t, format="JPEG", quality=int(rng.integers(84, 95)))
        elif tamper_type == 2:
            # Metadata editor software + bad rules (future/invalid date, dummy UTR)
            bad_dt = "2029-02-30 25:45" if i % 2 == 0 else "2014-05-10 10:15"
            bad_utr = "123456789012" if i % 2 == 0 else "111111111111"
            bad_vpa = "fake@@bank" if i % 2 == 0 else "not_a_upi_id"
            img_t, _ = _render_base_receipt(
                app_title="QuickPay UPI", accent=accent, bg=bg, hero_amount=amt,
                payee_name=payee, upi_handle=bad_vpa, utr=bad_utr, date_time_str=bad_dt,
            )
            fields_t["date_time"] = bad_dt
            fields_t["utr"] = bad_utr
            fields_t["upi_handle"] = bad_vpa
            info = PngImagePlugin.PngInfo()
            info.add_text("Software", "Adobe Photoshop 2025" if i % 2 == 0 else "Canva Design")
            p_t = out / f"tmp_{i:03d}_meta.png"
            img_t.save(p_t, format="PNG", pnginfo=info)
        elif tamper_type == 3:
            # Copy-move clone inside same image
            img_t, _ = _render_base_receipt(
                app_title="QuickPay UPI", accent=accent, bg=bg, hero_amount=amt,
                payee_name=payee, upi_handle=vpa, utr=utr, date_time_str=dt_str,
            )
            img_t.paste(img_t.crop((170, 342, 550, 444)), (170, 932))
            img_t.paste(img_t.crop((292, 188, 428, 282)), (538, 608))
            p_t = out / f"tmp_{i:03d}_clone.jpg"
            img_t.save(p_t, format="JPEG", quality=int(rng.integers(84, 94)))
        else:
            # Double-JPEG + spliced UTR/payee block
            img_t, _ = _render_base_receipt(
                app_title="QuickPay UPI", accent=accent, bg=bg, hero_amount=amt,
                payee_name=payee, upi_handle=vpa, utr=utr, date_time_str=dt_str,
            )
            img_t = _jpeg_roundtrip(img_t, quality=52)
            img_t = _jpeg_roundtrip(img_t, quality=75)
            up = Image.new("RGB", (400, 78), "#F9FAFB")
            ud = ImageDraw.Draw(up)
            ud.text((8, 6), "UTR / Ref No.", font=_load_font(20, False), fill="#64748B")
            ud.text((8, 34), "998877665544", font=_load_font(24, True, mono=True), fill="#020617")
            up = _add_subtle_sensor_grain(up, sigma=float(rng.uniform(5.0, 8.2)), seed=i + 90)
            img_t.paste(up, (56, 868))
            p_t = out / f"tmp_{i:03d}_dj.jpg"
            img_t.save(p_t, format="JPEG", quality=98)

        records.append({"path": str(p_t), "label": 1, "kind": f"tampered_{tamper_type}", "fields": fields_t})

    return records


if __name__ == "__main__":
    samples = generate_samples()
    print(f"Generated {len(samples)} synthetic receipts in {SAMPLES_DIR}:")
    for s in samples:
        print(f"  - {s['filename']} ({s['expected_band']} expected): {s['title']}")
