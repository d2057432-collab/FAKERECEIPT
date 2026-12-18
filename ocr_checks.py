"""
ocr_checks.py — OCR Wrapper, Geometry/Baseline Anomaly Checks, Rule Engine & Optional Gemini Hook.

Features:
  - Tesseract wrapper via pytesseract (auto-detects Windows install paths)
  - Clean graceful fallback if Tesseract binary is missing (never crashes; reports source transparently)
  - Always-on OpenCV text-line geometry analysis (detects baseline shifts, font-size jumps,
    and stroke-intensity mismatches even without an OCR binary!)
  - UPI field extraction: amount(s), payee, date/time, UPI handle, UTR/transaction ID, status
  - Schema & consistency checks: amount mismatch, expected-amount check, impossible timestamps,
    invalid UPI handles, dummy/malformed UTRs, font/baseline anomalies
  - Optional Gemini REST API multimodal hook (disabled cleanly when GEMINI_API_KEY is absent)
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image

try:
    import pytesseract
    from pytesseract import Output as TessOutput

    HAS_PYTESSERACT = True
except Exception:
    pytesseract = None  # type: ignore
    TessOutput = None  # type: ignore
    HAS_PYTESSERACT = False


# Common Windows installation paths for Tesseract-OCR
WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)

# Valid well-known UPI PSP suffixes (non-exhaustive; unknown suffixes only raise a soft notice)
COMMON_UPI_HANDLES = {
    "okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "ibl", "axl", "paytm",
    "upi", "apl", "waaxis", "wahdfcbank", "waicici", "wasbi", "fbl", "kotak",
    "indus", "barodampay", "sbi", "hdfcbank", "icici", "axisbank", "pnb",
    "boi", "cnrb", "unionbank", "idfcbank", "jio", "freecharge", "airtel",
    "amazonpay", "jupiteraxis", "sliceaxis", "fam", "naviaxis", "postbank",
    "ptyes", "ptaxis", "pthdfc", "ptsbi", "yesbank", "rbl", "federal",
}

DUMMY_UTRS = {
    "000000000000", "111111111111", "222222222222", "333333333333",
    "444444444444", "555555555555", "666666666666", "777777777777",
    "888888888888", "999999999999", "123456789012", "987654321098",
    "012345678901", "123456123456",
}

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def find_tesseract_binary() -> str | None:
    """Locate the Tesseract executable from env var, PATH, or common Windows paths."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    for candidate in WINDOWS_TESSERACT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def get_ocr_status() -> dict[str, Any]:
    """Return current OCR capability status for UI badges and diagnostics."""
    binary = find_tesseract_binary()
    available = bool(HAS_PYTESSERACT and binary)
    return {
        "pytesseract_installed": HAS_PYTESSERACT,
        "tesseract_binary": binary,
        "tesseract_available": available,
        "engine_label": "Tesseract OCR" if available else "Fallback (OpenCV Geometry + Rules)",
    }


def _preprocess_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    """Lightweight grayscale contrast boost for faster, cleaner CPU OCR."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Invert if overall screenshot is dark-mode
    if float(np.median(gray)) < 110:
        gray = 255 - gray
    # Mild upscale if image is narrow
    h, w = gray.shape
    if w < 700:
        scale = 900.0 / max(1, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Gentle denoise + adaptive sharpening
    gray = cv2.bilateralFilter(gray, 5, 45, 45)
    return gray


def _run_tesseract(image_path: str | Path) -> dict[str, Any]:
    """Attempt OCR via Tesseract; return clean fallback dictionary if unavailable."""
    binary = find_tesseract_binary()
    if not (HAS_PYTESSERACT and binary):
        return {
            "available": False,
            "raw_text": "",
            "words": [],
            "message": (
                "Tesseract binary not found. Running OpenCV text-geometry anomaly checks "
                "and fallback field verification."
            ),
        }

    pytesseract.pytesseract.tesseract_cmd = binary
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return {"available": False, "raw_text": "", "words": [], "message": "Could not read image for OCR."}

    proc = _preprocess_for_ocr(bgr)
    pil_gray = Image.fromarray(proc)

    try:
        # PSM 6 = single uniform block; works well on vertical receipts
        raw_text = pytesseract.image_to_string(pil_gray, config="--oem 3 --psm 6")
        data = pytesseract.image_to_data(pil_gray, config="--oem 3 --psm 6", output_type=TessOutput.DICT)
    except Exception as exc:
        return {
            "available": False,
            "raw_text": "",
            "words": [],
            "message": f"Tesseract failed ({type(exc).__name__}); using OpenCV geometry fallback.",
        }

    words: list[dict[str, Any]] = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if not txt or conf < 30:
            continue
        words.append(
            {
                "text": txt,
                "conf": round(conf, 1),
                "left": int(data["left"][i]),
                "top": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i]),
                "line_num": int(data["line_num"][i]),
                "par_num": int(data["par_num"][i]),
                "block_num": int(data["block_num"][i]),
            }
        )

    return {
        "available": True,
        "raw_text": raw_text,
        "words": words,
        "message": f"Tesseract extracted {len(words)} high-confidence tokens.",
    }


def _parse_amount_value(raw: str) -> float | None:
    cleaned = re.sub(r"[^\d.]", "", raw)
    if not cleaned:
        return None
    # Handle multiple dots gracefully
    if cleaned.count(".") > 1:
        parts = cleaned.split(".")
        cleaned = "".join(parts[:-1]) + "." + parts[-1]
    try:
        val = float(cleaned)
        return val if val >= 0 else None
    except ValueError:
        return None


def extract_fields_from_text(raw_text: str) -> dict[str, Any]:
    """Parse structured UPI receipt fields from OCR text using robust regex patterns."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    joined = "\n".join(lines)

    # 1. Amounts (₹, Rs., INR, or OCR-misread '2' / 'R' prefix in clear currency lines)
    amount_pattern = re.compile(
        r"(?:₹|Rs\.?|INR)\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)",
        re.IGNORECASE,
    )
    all_amounts: list[dict[str, Any]] = []
    for m in amount_pattern.finditer(joined):
        val = _parse_amount_value(m.group(1))
        if val is not None and val > 0:
            all_amounts.append({"raw": m.group(0).strip(), "value": round(val, 2)})

    primary_amount = f"{all_amounts[0]['value']:,.2f}" if all_amounts else ""

    # 2. UPI Handle (name@psp)
    handle_matches = re.findall(r"\b([a-zA-Z0-9._-]{2,64}@[a-zA-Z]{2,32})\b", joined)
    upi_handle = handle_matches[0] if handle_matches else ""

    # 3. UTR / UPI Transaction ID (typically 12 digits)
    utr = ""
    utr_label_match = re.search(
        r"(?:UTR|UPI\s*(?:Ref|Transaction|Txn)?\s*(?:ID|No\.?|Number)?|Ref(?:erence)?\s*(?:No\.?|ID)?)"
        r"[\s:#-]*([A-Za-z0-9]{6,22})",
        joined,
        re.IGNORECASE,
    )
    if utr_label_match:
        utr = utr_label_match.group(1).strip()
    else:
        # Fallback: standalone 12-digit numeric token
        twelve_match = re.search(r"(?<!\d)(\d{12})(?!\d)", joined)
        if twelve_match:
            utr = twelve_match.group(1)

    # 4. Date & Time
    date_time = ""
    dt_patterns = (
        r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}[,\s]+\d{1,2}:\d{2}(?:\s*[APap][Mm])?)\b",
        r"\b(\d{4}-\d{1,2}-\d{1,2}[,\sT]+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\b",
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}[,\s]+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\b",
    )
    for pat in dt_patterns:
        dm = re.search(pat, joined, re.IGNORECASE)
        if dm:
            date_time = dm.group(1).strip()
            break

    # 5. Payee (heuristic: line after "Paid to" / "To" / "Sent to")
    payee = ""
    payee_match = re.search(
        r"(?:Paid\s+to|Sent\s+to|Transfer\s+to|Payee|To)[:\s]+([^\n]{2,48})",
        joined,
        re.IGNORECASE,
    )
    if payee_match:
        payee = payee_match.group(1).strip(" :-")

    # 6. Status
    status = ""
    status_match = re.search(
        r"\b(Payment\s+Successful|Transaction\s+Successful|Completed|Successful|Success|Pending|Failed)\b",
        joined,
        re.IGNORECASE,
    )
    if status_match:
        status = status_match.group(1).strip().title()

    return {
        "amount": primary_amount,
        "all_amounts": all_amounts,
        "payee": payee,
        "date_time": date_time,
        "upi_handle": upi_handle,
        "utr": utr,
        "status": status,
    }


def _parse_and_validate_timestamp(dt_str: str) -> dict[str, Any]:
    """Validate receipt timestamp for impossible dates, invalid times, or future dates."""
    if not dt_str or not dt_str.strip():
        return {"status": "neutral", "valid": None, "note": "Timestamp not available for validation."}

    text = dt_str.strip()
    now = datetime.now()

    # Check ISO-like YYYY-MM-DD HH:MM(:SS)?
    m_iso = re.match(
        r"^(\d{4})-(\d{1,2})-(\d{1,2})[,\sT]+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([APap][Mm]))?$",
        text,
    )
    if m_iso:
        year, month, day = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        hour, minute = int(m_iso.group(4)), int(m_iso.group(5))
        sec = int(m_iso.group(6) or 0)
        ampm = (m_iso.group(7) or "").lower()
    else:
        # Check "18 Dec 2026, 11:30 AM"
        m_txt = re.match(
            r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})[,\s]+(\d{1,2}):(\d{2})(?:\s*([APap][Mm]))?$",
            text,
        )
        if m_txt:
            day = int(m_txt.group(1))
            month_name = m_txt.group(2).lower()
            month = MONTH_MAP.get(month_name, 0)
            year = int(m_txt.group(3))
            hour, minute, sec = int(m_txt.group(4)), int(m_txt.group(5)), 0
            ampm = (m_txt.group(6) or "").lower()
        else:
            # Check DD/MM/YYYY HH:MM
            m_dmy = re.match(
                r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})[,\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([APap][Mm]))?$",
                text,
            )
            if not m_dmy:
                return {
                    "status": "warning",
                    "valid": False,
                    "note": f"Unrecognized timestamp format '{text}'. Manual verification recommended.",
                }
            day, month = int(m_dmy.group(1)), int(m_dmy.group(2))
            year = int(m_dmy.group(3))
            if year < 100:
                year += 2000
            hour, minute = int(m_dmy.group(4)), int(m_dmy.group(5))
            sec = int(m_dmy.group(6) or 0)
            ampm = (m_dmy.group(7) or "").lower()

    # Validate explicit time bounds before datetime construction
    if ampm:
        if hour < 1 or hour > 12:
            return {
                "status": "fail",
                "valid": False,
                "note": f"Impossible 12-hour clock value ({hour}:{minute:02d} {ampm.upper()}) in '{text}'.",
            }
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    if hour > 23 or minute > 59 or sec > 59:
        return {
            "status": "fail",
            "valid": False,
            "note": f"Impossible time value ({hour:02d}:{minute:02d}) in timestamp '{text}'.",
        }

    try:
        parsed = datetime(year, month, day, hour, minute, sec)
    except ValueError:
        return {
            "status": "fail",
            "valid": False,
            "note": f"Impossible calendar date in timestamp '{text}' (day/month out of range).",
        }

    # Check UPI launch era (UPI launched April 2016)
    if parsed.year < 2016:
        return {
            "status": "fail",
            "valid": False,
            "note": f"Pre-UPI era date detected ({parsed.strftime('%Y-%m-%d')}). UPI launched in 2016.",
        }

    # Check future timestamp (allow 10 min tolerance for device clock skew)
    if parsed > now + timedelta(minutes=10):
        delta_days = (parsed - now).days
        return {
            "status": "fail",
            "valid": False,
            "note": (
                f"Future timestamp detected ({parsed.strftime('%Y-%m-%d %H:%M')}, "
                f"~{max(1, delta_days)}d ahead of current system clock)."
            ),
        }

    return {
        "status": "pass",
        "valid": True,
        "parsed": parsed.isoformat(),
        "note": f"Timestamp '{text}' is valid and chronologically plausible.",
    }


def detect_text_geometry_anomalies(image_path: str | Path) -> dict[str, Any]:
    """
    OpenCV-based font-size, baseline shift, and stroke-intensity anomaly detector.
    Runs 100% locally with ZERO OCR binary dependency — catches shifted/pasted digits
    and mismatched font sizes inside text rows (especially the hero amount row).
    """
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return {"anomaly_score": 0.0, "findings": [], "rows_analyzed": 0}

    h, w = bgr.shape[:2]
    # Standardize width to 720 for consistent pixel thresholds
    if w > 900 or w < 500:
        scale = 720.0 / float(w)
        bgr = cv2.resize(bgr, (720, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Dark-mode aware adaptive foreground extraction
    is_dark = float(np.median(gray)) < 110
    if is_dark:
        bin_fg = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -14
        )
    else:
        bin_fg = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
        )

    # Group text rows via horizontal morphological closing
    kernel_row = cv2.getStructuringElement(cv2.MORPH_RECT, (26, 3))
    row_mask = cv2.dilate(bin_fg, kernel_row, iterations=1)
    num_row_labels, _, row_stats, _ = cv2.connectedComponentsWithStats(row_mask, connectivity=8)

    findings: list[dict[str, Any]] = []
    rows_analyzed = 0
    max_baseline_shift = 0.0
    max_height_ratio = 1.0
    max_fill_diff = 0.0

    for rl in range(1, num_row_labels):
        rx = int(row_stats[rl, cv2.CC_STAT_LEFT])
        ry = int(row_stats[rl, cv2.CC_STAT_TOP])
        rw = int(row_stats[rl, cv2.CC_STAT_WIDTH])
        rh = int(row_stats[rl, cv2.CC_STAT_HEIGHT])

        # Skip tiny icons, huge card borders, and full-width separator lines
        if rw < 65 or rh < 16 or rh > 110 or rw > int(w * 0.88):
            continue
        if ry < int(h * 0.06) or ry + rh > int(h * 0.94):
            continue

        # Ignore rows that look like thin horizontal divider lines
        if rh < 18 and rw > 350:
            continue

        roi_bin = bin_fg[ry : ry + rh, rx : rx + rw]
        roi_gray = gray[ry : ry + rh, rx : rx + rw]
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)

        glyphs = []
        for ci in range(1, n_cc):
            gx = int(cc_stats[ci, cv2.CC_STAT_LEFT])
            gy = int(cc_stats[ci, cv2.CC_STAT_TOP])
            gw = int(cc_stats[ci, cv2.CC_STAT_WIDTH])
            gh = int(cc_stats[ci, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[ci, cv2.CC_STAT_AREA])

            # Filter punctuation (dots/commas), noise, and wide solid badges
            if gh < 10 or gw < 3 or area < 24:
                continue
            if gh > int(rh * 1.15) or gw > int(gh * 1.8):
                continue

            glyph_mask = cc_labels == ci
            mean_intensity = float(np.mean(roi_gray[glyph_mask]))
            glyphs.append(
                {
                    "x": rx + gx,
                    "y": ry + gy,
                    "w": gw,
                    "h": gh,
                    "bottom": ry + gy + gh,
                    "intensity": mean_intensity,
                }
            )

        if len(glyphs) < 4:
            continue

        # Focus on cohesive numeric/large-text clusters (ignore tiny punctuation left over)
        heights = np.array([g["h"] for g in glyphs], dtype=np.float32)
        h_med = float(np.median(heights))
        if h_med < 14:
            continue

        rows_analyzed += 1
        # Keep glyphs that are at least 55% of row median height (so commas/periods don't trigger false alarms)
        core = [g for g in glyphs if g["h"] >= h_med * 0.55 and g["w"] >= 4]
        if len(core) < 4:
            continue

        core_heights = np.array([g["h"] for g in core], dtype=np.float32)
        core_bottoms = np.array([g["bottom"] for g in core], dtype=np.float32)
        core_tops = np.array([g["y"] for g in core], dtype=np.float32)
        core_ints = np.array([g["intensity"] for g in core], dtype=np.float32)

        ch_med = float(np.median(core_heights))
        cb_med = float(np.median(core_bottoms))
        ct_med = float(np.median(core_tops))
        ci_med = float(np.median(core_ints))

        # Check relative baseline jitter & font height jump.
        # Important: On large hero amount rows (ch_med >= 26), digits have NO descenders,
        # so baseline and height checks can be strict. On small mixed-case lines, lowercase
        # descenders ('y', 'p', 'g', 'q') drop below the baseline while their top edge stays
        # aligned with the x-height, so require BOTH top & bottom displacement to avoid false positives.
        is_large_row = ch_med >= 26
        bottom_devs = np.abs(core_bottoms - cb_med) / max(ch_med, 1.0)
        top_devs = np.abs(core_tops - ct_med) / max(ch_med, 1.0)
        height_ratios = np.maximum(core_heights / max(ch_med, 1.0), ch_med / np.maximum(core_heights, 1.0))
        fill_diffs = np.abs(core_ints - ci_med)

        if is_large_row:
            row_max_shift = float(np.max(bottom_devs))
            row_max_hr = float(np.max(height_ratios))
            shift_thresh = 0.14
            hr_thresh = 1.24
        else:
            # Exclude normal descenders by checking vertical center shift AND stricter ratio
            center_devs = np.minimum(bottom_devs, top_devs)
            row_max_shift = float(np.max(center_devs))
            row_max_hr = float(np.max(height_ratios))
            shift_thresh = 0.36
            hr_thresh = 1.78

        row_max_fill = float(np.max(fill_diffs))

        if row_max_shift > shift_thresh:
            max_baseline_shift = max(max_baseline_shift, row_max_shift)
            findings.append(
                {
                    "type": "baseline_shift",
                    "severity": "high" if is_large_row and row_max_shift > 0.18 else "medium",
                    "row_y": ry,
                    "row_h": rh,
                    "metric": round(row_max_shift, 3),
                    "note": (
                        f"{'Large text/amount row' if is_large_row else 'Text row'} at y={ry}px shows "
                        f"{row_max_shift * 100:.1f}% vertical baseline shift."
                    ),
                }
            )

        if row_max_hr > hr_thresh:
            max_height_ratio = max(max_height_ratio, row_max_hr)
            findings.append(
                {
                    "type": "font_size_jump",
                    "severity": "high" if is_large_row and row_max_hr > 1.32 else "medium",
                    "row_y": ry,
                    "row_h": rh,
                    "metric": round(row_max_hr, 2),
                    "note": (
                        f"{'Large text/amount row' if is_large_row else 'Text row'} at y={ry}px has "
                        f"{row_max_hr:.2f}x character height mismatch."
                    ),
                }
            )

        # Ink darkness mismatch (e.g., pure #000 pasted digit next to #1F2937 original text)
        if is_large_row and row_max_fill > 28.0:
            max_fill_diff = max(max_fill_diff, row_max_fill)
            findings.append(
                {
                    "type": "ink_mismatch",
                    "severity": "medium",
                    "row_y": ry,
                    "row_h": rh,
                    "metric": round(row_max_fill, 1),
                    "note": (
                        f"Large text row at y={ry}px exhibits uneven glyph intensity "
                        f"(Δ={row_max_fill:.1f}/255), typical of pasted characters."
                    ),
                }
            )

    # Deduplicate/cap findings to top 5 most severe
    findings.sort(key=lambda f: (0 if f["severity"] == "high" else 1, -f["metric"]))
    findings = findings[:5]

    # Combine into 0..100 geometry anomaly score
    high_count = sum(1 for f in findings if f["severity"] == "high")
    med_count = sum(1 for f in findings if f["severity"] == "medium")
    score = float(np.clip(high_count * 38.0 + med_count * 18.0, 0.0, 100.0))

    return {
        "rows_analyzed": rows_analyzed,
        "findings": findings,
        "max_baseline_shift": round(max_baseline_shift, 3),
        "max_height_ratio": round(max_height_ratio, 2),
        "max_fill_diff": round(max_fill_diff, 1),
        "anomaly_score": round(score, 1),
    }


def _check_tesseract_line_anomalies(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Complement OpenCV geometry checks with Tesseract word-level baseline/height variance."""
    if not words:
        return []

    lines: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for w in words:
        key = (w["block_num"], w["par_num"], w["line_num"])
        lines.setdefault(key, []).append(w)

    anomalies: list[dict[str, Any]] = []
    for _, line_words in lines.items():
        if len(line_words) < 3:
            continue
        bottoms = np.array([w["top"] + w["height"] for w in line_words], dtype=np.float32)
        heights = np.array([w["height"] for w in line_words], dtype=np.float32)
        h_med = float(np.median(heights))
        if h_med < 14:
            continue
        b_spread = float(np.max(bottoms) - np.min(bottoms)) / h_med
        h_ratio = float(np.max(heights) / max(1.0, np.min(heights)))
        if b_spread > 0.35 or h_ratio > 1.55:
            anomalies.append(
                {
                    "text": " ".join(w["text"] for w in line_words)[:50],
                    "baseline_spread": round(b_spread, 2),
                    "height_ratio": round(h_ratio, 2),
                }
            )
    return anomalies[:3]


def evaluate_rule_checks(
    fields: dict[str, Any],
    geometry: dict[str, Any],
    expected_amount: float | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all schema, consistency, timestamp, UTR, UPI handle, and font-anomaly rules."""
    rules: list[dict[str, Any]] = []

    # 1. Amount presence & internal consistency check
    all_amounts = fields.get("all_amounts") or []
    primary_amount_str = str(fields.get("amount") or "").strip()
    primary_val = _parse_amount_value(primary_amount_str) if primary_amount_str else None

    if primary_val is None and all_amounts:
        primary_val = all_amounts[0]["value"]

    distinct_vals = sorted({round(float(a["value"]), 2) for a in all_amounts if a.get("value") is not None})
    if len(distinct_vals) >= 2:
        rules.append(
            {
                "id": "amount_consistency",
                "label": "Amount Consistency (Internal)",
                "status": "fail",
                "points": 34,
                "value": ", ".join(f"₹{v:,.2f}" for v in distinct_vals),
                "note": (
                    f"Conflicting currency amounts found on the same receipt "
                    f"({', '.join(f'₹{v:,.2f}' for v in distinct_vals)}). Strong indicator of partial editing."
                ),
            }
        )
    elif primary_val is not None:
        rules.append(
            {
                "id": "amount_consistency",
                "label": "Amount Consistency (Internal)",
                "status": "pass",
                "points": 0,
                "value": f"₹{primary_val:,.2f}",
                "note": f"Consistent amount detected (₹{primary_val:,.2f}) with no conflicting values.",
            }
        )
    else:
        rules.append(
            {
                "id": "amount_consistency",
                "label": "Amount Consistency (Internal)",
                "status": "neutral",
                "points": 0,
                "value": "Not extracted",
                "note": "No amount text extracted automatically. Use manual field verification if needed.",
            }
        )

    # 2. Expected amount cross-check (if provided by merchant/user)
    if expected_amount is not None and expected_amount > 0:
        if primary_val is not None:
            if abs(primary_val - expected_amount) > 0.01:
                rules.append(
                    {
                        "id": "expected_amount",
                        "label": "Expected Amount Match",
                        "status": "fail",
                        "points": 32,
                        "value": f"Receipt ₹{primary_val:,.2f} vs Expected ₹{expected_amount:,.2f}",
                        "note": (
                            f"Receipt shows ₹{primary_val:,.2f}, which DOES NOT match expected "
                            f"order amount ₹{expected_amount:,.2f}."
                        ),
                    }
                )
            else:
                rules.append(
                    {
                        "id": "expected_amount",
                        "label": "Expected Amount Match",
                        "status": "pass",
                        "points": 0,
                        "value": f"Matched ₹{expected_amount:,.2f}",
                        "note": "Receipt amount matches the merchant-provided expected amount.",
                    }
                )
        else:
            rules.append(
                {
                    "id": "expected_amount",
                    "label": "Expected Amount Match",
                    "status": "warning",
                    "points": 8,
                    "value": f"Expected ₹{expected_amount:,.2f}",
                    "note": "Could not auto-extract receipt amount to compare against expected amount.",
                }
            )

    # 3. Timestamp plausibility check
    ts_res = _parse_and_validate_timestamp(str(fields.get("date_time") or ""))
    ts_points = 0 if ts_res["status"] in ("pass", "neutral") else (22 if ts_res["status"] == "fail" else 8)
    rules.append(
        {
            "id": "timestamp_validity",
            "label": "Timestamp Plausibility",
            "status": ts_res["status"],
            "points": ts_points,
            "value": str(fields.get("date_time") or "Not extracted"),
            "note": ts_res["note"],
        }
    )

    # 4. UPI Handle format check
    handle = str(fields.get("upi_handle") or "").strip()
    if not handle:
        rules.append(
            {
                "id": "upi_handle",
                "label": "UPI Handle Syntax",
                "status": "neutral",
                "points": 0,
                "value": "Not extracted",
                "note": "UPI ID / VPA not detected (some minimal screens hide VPA).",
            }
        )
    elif not re.match(r"^[a-zA-Z0-9._-]{2,64}@[a-zA-Z]{2,32}$", handle):
        rules.append(
            {
                "id": "upi_handle",
                "label": "UPI Handle Syntax",
                "status": "fail",
                "points": 16,
                "value": handle,
                "note": f"Malformed UPI handle '{handle}'. Expected format: name@bankhandle.",
            }
        )
    else:
        suffix = handle.split("@", 1)[1].lower()
        if suffix in COMMON_UPI_HANDLES:
            rules.append(
                {
                    "id": "upi_handle",
                    "label": "UPI Handle Syntax",
                    "status": "pass",
                    "points": 0,
                    "value": handle,
                    "note": f"Valid UPI ID syntax with recognized PSP handle '@{suffix}'.",
                }
            )
        else:
            rules.append(
                {
                    "id": "upi_handle",
                    "label": "UPI Handle Syntax",
                    "status": "warning",
                    "points": 7,
                    "value": handle,
                    "note": f"Syntactically valid VPA, but '@{suffix}' is not in the common PSP list.",
                }
            )

    # 5. UTR / Transaction ID validation (NPCI standard 12 digits)
    utr = re.sub(r"\s+", "", str(fields.get("utr") or ""))
    if not utr:
        rules.append(
            {
                "id": "utr_format",
                "label": "UTR / Transaction ID Format",
                "status": "neutral",
                "points": 0,
                "value": "Not extracted",
                "note": "UTR/Ref ID not extracted. Always cross-check the 12-digit UTR in your bank app.",
            }
        )
    elif utr in DUMMY_UTRS or (utr.isdigit() and len(set(utr)) <= 2):
        rules.append(
            {
                "id": "utr_format",
                "label": "UTR / Transaction ID Format",
                "status": "fail",
                "points": 22,
                "value": utr,
                "note": f"Placeholder/sequential dummy UTR detected ('{utr}').",
            }
        )
    elif re.match(r"^\d{12}$", utr):
        rules.append(
            {
                "id": "utr_format",
                "label": "UTR / Transaction ID Format",
                "status": "pass",
                "points": 0,
                "value": utr,
                "note": "Matches standard 12-digit numeric NPCI UTR format.",
            }
        )
    elif re.match(r"^[A-Za-z0-9]{10,22}$", utr):
        rules.append(
            {
                "id": "utr_format",
                "label": "UTR / Transaction ID Format",
                "status": "warning",
                "points": 8,
                "value": utr,
                "note": f"Alphanumeric or non-12-digit reference ID ('{utr}'). Verify against bank statement.",
            }
        )
    else:
        rules.append(
            {
                "id": "utr_format",
                "label": "UTR / Transaction ID Format",
                "status": "fail",
                "points": 15,
                "value": utr,
                "note": f"Invalid UTR/Transaction ID format ('{utr}').",
            }
        )

    # 6. Font-size / Baseline geometry check
    geo_score = float(geometry.get("anomaly_score") or 0.0)
    geo_findings = geometry.get("findings") or []
    if geo_findings:
        has_high = any(f.get("severity") == "high" for f in geo_findings)
        pts = min(34, int(round(geo_score * 0.65)))
        rules.append(
            {
                "id": "text_geometry",
                "label": "Font Size & Baseline Alignment",
                "status": "fail" if has_high or len(geo_findings) >= 2 else "warning",
                "points": pts,
                "value": f"{len(geo_findings)} anomaly(s) across {geometry.get('rows_analyzed', 0)} rows",
                "note": " ".join(f["note"] for f in geo_findings[:2]),
            }
        )
    else:
        rules.append(
            {
                "id": "text_geometry",
                "label": "Font Size & Baseline Alignment",
                "status": "pass",
                "points": 0,
                "value": f"{geometry.get('rows_analyzed', 0)} text rows aligned",
                "note": "No significant baseline shifts, font-size jumps, or ink-density mismatches detected.",
            }
        )

    return rules


def run_ocr_and_rules(
    image_path: str | Path,
    manual_fields: dict[str, str] | None = None,
    demo_sidecar_fields: dict[str, Any] | None = None,
    expected_amount: float | None = None,
) -> dict[str, Any]:
    """
    Execute OCR extraction (with clean fallback), text-geometry checks, and rule evaluation.
    Field precedence:
      1. Manual user overrides (if explicitly supplied)
      2. Real Tesseract OCR output (when binary is installed)
      3. Demo sample sidecar (ONLY for built-in offline synthetic test samples when Tesseract is absent,
         transparently labeled as 'synthetic_demo_sidecar')
    """
    ocr_status = get_ocr_status()
    tess = _run_tesseract(image_path)
    geometry = detect_text_geometry_anomalies(image_path)
    tess_line_anomalies = _check_tesseract_line_anomalies(tess.get("words", []))

    if tess["available"] and tess.get("raw_text", "").strip():
        fields = extract_fields_from_text(tess["raw_text"])
        field_source = "tesseract"
    elif demo_sidecar_fields:
        fields = {
            "amount": str(demo_sidecar_fields.get("amount", "")),
            "all_amounts": demo_sidecar_fields.get("all_amounts", []),
            "payee": str(demo_sidecar_fields.get("payee", "")),
            "date_time": str(demo_sidecar_fields.get("date_time", "")),
            "upi_handle": str(demo_sidecar_fields.get("upi_handle", "")),
            "utr": str(demo_sidecar_fields.get("utr", "")),
            "status": str(demo_sidecar_fields.get("status", "")),
        }
        field_source = "synthetic_demo_sidecar"
    else:
        fields = {
            "amount": "",
            "all_amounts": [],
            "payee": "",
            "date_time": "",
            "upi_handle": "",
            "utr": "",
            "status": "",
        }
        field_source = "unavailable"

    # Apply explicit manual overrides (e.g., user typed fields during offline fallback demo)
    if manual_fields:
        overrode_any = False
        for key in ("amount", "payee", "date_time", "upi_handle", "utr", "status"):
            val = str(manual_fields.get(key, "")).strip()
            if val:
                fields[key] = val
                overrode_any = True
                if key == "amount":
                    parsed = _parse_amount_value(val)
                    if parsed is not None:
                        fields["all_amounts"] = [{"raw": f"₹{parsed:,.2f}", "value": round(parsed, 2)}]
        if overrode_any:
            field_source = "manual_input" if field_source == "unavailable" else f"{field_source}+manual"

    rules = evaluate_rule_checks(fields, geometry, expected_amount=expected_amount)

    return {
        "ocr_status": ocr_status,
        "tesseract_message": tess["message"],
        "field_source": field_source,
        "raw_text": tess.get("raw_text", "")[:1500],
        "fields": fields,
        "geometry": geometry,
        "tesseract_line_anomalies": tess_line_anomalies,
        "rules": rules,
    }


def get_gemini_api_key() -> str:
    """Return configured GEMINI_API_KEY or empty string when unset/placeholder."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return ""
    lowered = key.lower()
    if lowered.startswith(("your_", "paste_", "replace_", "<", "sk-placeholder")):
        return ""
    return key


def _encode_image_b64(path: str | Path, max_dim: int = 768) -> str | None:
    try:
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        return None


def analyze_crops_with_gemini(
    image_path: str | Path,
    crop_paths: list[str],
    forensic_summary: dict[str, Any],
    ocr_fields: dict[str, Any],
    flagged_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Optional Gemini API multimodal explanation hook.
    Gracefully disabled (zero network call) when GEMINI_API_KEY is not configured.
    """
    api_key = get_gemini_api_key()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    if not api_key:
        return {
            "enabled": False,
            "status": "disabled",
            "model": model,
            "summary": (
                "Optional Gemini multimodal explanation is disabled (GEMINI_API_KEY not set). "
                "All forensic heatmaps, OCR checks, and risk scores above ran 100% locally."
            ),
        }

    parts: list[dict[str, Any]] = []
    prompt_context = {
        "ela": forensic_summary.get("ela", {}),
        "noise_and_edge": forensic_summary.get("noise_and_edge", {}),
        "metadata_editor_hits": forensic_summary.get("metadata", {}).get("editor_hits", []),
        "ocr_fields": {k: v for k, v in ocr_fields.items() if k != "all_amounts"},
        "flagged_rules": [{"label": r["label"], "status": r["status"], "note": r["note"]} for r in flagged_rules],
    }

    prompt = (
        "You are a UPI payment receipt forensics assistant helping a student/merchant understand "
        "why automated image-forensics signals flagged a receipt screenshot. "
        "Inspect the full receipt and any zoomed suspicious crop(s). In 3–4 concise bullet points, "
        "summarize visual signs that look suspicious OR explain why the image appears consistent "
        "(remember: WhatsApp strips EXIF, so missing EXIF is neutral). "
        "End with a 1-sentence reminder that this is decision-support, not legal proof.\n\n"
        f"Automated Signals:\n{json.dumps(prompt_context, indent=2)}"
    )
    parts.append({"text": prompt})

    main_b64 = _encode_image_b64(image_path, max_dim=800)
    if main_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": main_b64}})

    for cp in crop_paths[:2]:
        cb64 = _encode_image_b64(cp, max_dim=512)
        if cb64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": cb64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
    }

    try:
        resp = requests.post(url, params={"key": api_key}, json=payload, timeout=18)
        if resp.status_code != 200:
            return {
                "enabled": True,
                "status": "error",
                "model": model,
                "summary": f"Gemini API returned HTTP {resp.status_code}. Local forensic score remains valid.",
            }
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        return {
            "enabled": True,
            "status": "ok",
            "model": model,
            "summary": text or "Gemini returned an empty explanation.",
        }
    except Exception as exc:
        return {
            "enabled": True,
            "status": "error",
            "model": model,
            "summary": f"Gemini explanation unavailable ({type(exc).__name__}). Local forensic score remains valid.",
        }


def ask_gemini_followup(
    image_path: str | Path,
    forensic_summary: dict[str, Any],
    ocr_fields: dict[str, Any],
    question: str,
) -> dict[str, Any]:
    """
    Interactive Gemini Q&A hook for answering specific merchant/viva questions about
    an analyzed receipt. Gracefully disabled when GEMINI_API_KEY is absent.
    """
    api_key = get_gemini_api_key()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    q = (question or "").strip()[:400]

    if not q:
        return {"enabled": bool(api_key), "status": "error", "answer": "Please enter a question."}
    if not api_key:
        return {
            "enabled": False,
            "status": "disabled",
            "model": model,
            "answer": (
                "Interactive Gemini Q&A is disabled because GEMINI_API_KEY is not set in `.env`. "
                "Add a Gemini API key to ask custom questions — all local forensics and ML predictions "
                "continue working offline."
            ),
        }

    ctx = {
        "ela": forensic_summary.get("ela", {}),
        "noise_and_edge": forensic_summary.get("noise_and_edge", {}),
        "jpeg_ghost": forensic_summary.get("jpeg_ghost", {}),
        "copy_move": forensic_summary.get("copy_move", {}),
        "metadata_editor_hits": forensic_summary.get("metadata", {}).get("editor_hits", []),
        "ocr_fields": {k: v for k, v in ocr_fields.items() if k != "all_amounts"},
    }
    prompt = (
        "You are FakeReceipt's forensic assistant. Answer the user's question concisely (max 5 sentences) "
        "based on the receipt image and extracted forensic metrics. Remind them briefly that screenshots "
        "are not legal proof and bank verification is mandatory.\n\n"
        f"Metrics: {json.dumps(ctx)}\nUser question: {q}"
    )
    parts: list[dict[str, Any]] = [{"text": prompt}]
    main_b64 = _encode_image_b64(image_path, max_dim=800)
    if main_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": main_b64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        resp = requests.post(
            url,
            params={"key": api_key},
            json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.25, "maxOutputTokens": 320}},
            timeout=18,
        )
        if resp.status_code != 200:
            return {"enabled": True, "status": "error", "model": model, "answer": f"Gemini API HTTP {resp.status_code}."}
        text = (
            resp.json()
            .get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        return {"enabled": True, "status": "ok", "model": model, "answer": text or "No answer returned."}
    except Exception as exc:
        return {"enabled": True, "status": "error", "model": model, "answer": f"Request failed ({type(exc).__name__})."}
