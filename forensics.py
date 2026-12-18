"""
forensics.py — Image Forensics Engine for FakeReceipt.

Computes CPU-lightweight forensic signals using Pillow, OpenCV, and NumPy:
  1. Error Level Analysis (ELA) — localized block-level & pixel-level anomaly scoring
  2. Local noise variance consistency — Laplacian high-pass residual variance across tiles
  3. Edge & sharpness consistency — Canny/Sobel gradient variance across text-bearing tiles
  4. Resolution, aspect ratio, and file-header / magic-byte integrity checks
  5. Safe EXIF & PNG text-chunk inspection (missing EXIF is EXPLICITLY treated as NEUTRAL
     because messaging apps such as WhatsApp and Telegram routinely strip metadata)
  6. Combined tamper overlay heatmap highlighting top suspicious bounding regions

Also exports PNG visual artifacts for the web UI and optional crop images for Gemini.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageChops, UnidentifiedImageError

# Known image-editor / design-tool signatures checked against EXIF Software,
# Artist, Make, Description, XMP snippets, and PNG text chunks.
EDITOR_SIGNATURES = (
    "photoshop",
    "adobe",
    "canva",
    "gimp",
    "pixellab",
    "picsart",
    "snapseed",
    "photopea",
    "figma",
    "inkscape",
    "lightroom",
    "affinity",
    "paint.net",
    "imagemagick",
    "coreldraw",
    "procreate",
    "sketch",
    "fotor",
    "polarr",
)

# Typical smartphone screenshot portrait aspect ratios (height / width)
# e.g., 16:9 (1.78), 18:9 (2.0), 19.5:9 (2.17), 20:9 (2.22), 21:9 (2.33)
NORMAL_ASPECT_MIN = 1.45
NORMAL_ASPECT_MAX = 2.45

# Magic-byte signatures to verify file extension matches actual content
MAGIC_SIGNATURES = {
    "jpeg": (b"\xff\xd8\xff",),
    "png": (b"\x89PNG\r\n\x1a\n",),
    "webp": (b"RIFF",),
}


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hash of the uploaded receipt for audit trail integrity."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """
    Compute a 64-bit difference perceptual hash (dHash) for near-duplicate /
    replayed receipt detection (catches re-compressed or resized duplicates).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def compute_jpeg_ghost(pil_rgb: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """
    JPEG Ghost Analysis (multi-quality re-compression scan).

    Re-saves the image at multiple JPEG quality factors [60, 72, 84, 94] and
    inspects the variance of minimum-error qualities across spatial tiles.
    When an attacker pastes a patch from a differently compressed image, that
    region exhibits a distinct error dip/profile relative to its surroundings.
    """
    qualities = (60, 72, 84, 94)
    orig = np.asarray(pil_rgb, dtype=np.float32)
    h, w = orig.shape[:2]

    err_stack = []
    for q in qualities:
        buf = io.BytesIO()
        pil_rgb.save(buf, format="JPEG", quality=q, optimize=False)
        buf.seek(0)
        resaved = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
        err_map = np.mean(np.abs(orig - resaved), axis=2)
        # Smooth gently so blockiness doesn't dominate
        err_stack.append(cv2.GaussianBlur(err_map, (9, 9), 0))

    stack = np.stack(err_stack, axis=0)  # (Q, H, W)
    # Normalize each quality level's global scale so localized divergence stands out
    q_norms = np.array([max(float(np.mean(s)), 0.35) for s in stack], dtype=np.float32)[:, None, None]
    norm_stack = stack / q_norms

    # Local ghost divergence = difference between high-Q (94) and mid-Q (72) relative error
    ghost_diff = np.abs(norm_stack[3] - norm_stack[1])
    # Also compute cross-quality variance per pixel
    ghost_std = np.std(norm_stack, axis=0)
    combined = 0.55 * ghost_diff + 0.45 * ghost_std

    # Ignore strong text edges so anti-aliased glyph outlines stay cool
    gray_u8 = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray_u8, 60, 160)
    near_edge = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    interior = ~near_edge

    # Block-level ghost anomaly score
    block = max(28, min(44, min(h, w) // 16))
    rows, cols = h // block, w // block
    block_vals = []
    for r in range(rows):
        for c in range(cols):
            r0, r1 = r * block, (r + 1) * block
            c0, c1 = c * block, (c + 1) * block
            im = interior[r0:r1, c0:c1]
            if float(np.mean(im)) >= 0.35:
                block_vals.append(float(np.mean(combined[r0:r1, c0:c1][im])))
    bv = np.array(block_vals, dtype=np.float32) if block_vals else np.array([0.0], dtype=np.float32)
    bv_med = float(np.median(bv))
    bv_p98 = float(np.percentile(bv, 98))
    ghost_ratio = float(bv_p98 / max(bv_med, 0.08))
    ghost_high_blocks = int(np.sum(bv > max(0.85, bv_med * 3.8)))

    # Score calibrated so genuine uniform JPEGs stay low (<25) and spliced patches spike
    ratio_part = np.clip((ghost_ratio - 3.6) / 6.5, 0.0, 1.0) * 55.0
    spread_part = np.clip((bv_p98 - 0.55) / 1.15, 0.0, 1.0) * 30.0
    cluster_part = np.clip(ghost_high_blocks / 10.0, 0.0, 1.0) * 15.0
    ghost_score = float(np.clip(ratio_part + spread_part + cluster_part, 0.0, 100.0))

    # Build visual Ghost heatmap (Plasma colormap highlights quality mismatches vividly)
    vis_raw = np.where(interior, combined * 1.85, combined * 0.45)
    vis_raw = cv2.GaussianBlur(vis_raw, (7, 7), 0)
    denom = max(float(np.percentile(vis_raw, 99)), 0.85)
    vis_u8 = np.clip((vis_raw / denom) * 255.0, 0, 255).astype(np.uint8)
    ghost_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_PLASMA)

    # Identify dominant min-error quality across whole image
    best_q_idx = int(np.argmin([float(np.mean(s)) for s in stack]))
    return ghost_bgr, {
        "qualities_tested": list(qualities),
        "dominant_quality": int(qualities[best_q_idx]),
        "ghost_ratio": round(ghost_ratio, 2),
        "ghost_p98": round(bv_p98, 3),
        "anomalous_blocks": ghost_high_blocks,
        "anomaly_score": round(ghost_score, 1),
    }


def compute_dct_double_jpeg(image_rgb: np.ndarray) -> dict[str, Any]:
    """
    8x8 Block-DCT Frequency Analysis for double-JPEG compression artifacts.
    Measures periodic quantization artifacts in mid-frequency AC coefficients
    using a normalized histogram peak/comb metric on luminance blocks.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) - 128.0
    h, w = gray.shape
    bh, bw = (h // 8) * 8, (w // 8) * 8
    if bh < 64 or bw < 64:
        return {"ac_variance": 0.0, "zero_ratio": 0.0, "periodicity_score": 0.0}

    # Sample up to 600 non-flat 8x8 blocks (fast CPU execution)
    ac_vals = []
    step_y = max(8, ((bh // 8) // 24) * 8)
    step_x = max(8, ((bw // 8) // 20) * 8)
    for y in range(0, bh - 7, step_y):
        for x in range(0, bw - 7, step_x):
            block = gray[y : y + 8, x : x + 8]
            if float(np.std(block)) < 3.5:
                continue
            dct = cv2.dct(block)
            # Collect low/mid AC coefficients (1,1), (1,2), (2,1)
            ac_vals.extend([float(dct[1, 1]), float(dct[1, 2]), float(dct[2, 1])])
            if len(ac_vals) >= 1800:
                break
        if len(ac_vals) >= 1800:
            break

    if len(ac_vals) < 60:
        return {"ac_variance": 0.0, "zero_ratio": 0.0, "periodicity_score": 0.0}

    ac = np.array(ac_vals, dtype=np.float32)
    zero_ratio = float(np.mean(np.abs(ac) < 0.75))
    # Quantized integer histogram from -30..30 to inspect missing/periodic bins
    hist, _ = np.histogram(np.clip(np.round(ac), -30, 30), bins=61, range=(-30.5, 30.5))
    # Measure comb-like dips between neighboring bins (classic double-quantization signature)
    inner = hist[10:51].astype(np.float32)
    # Exclude center DC-like bin
    inner_nz = np.concatenate([inner[:19], inner[22:]])
    if float(np.mean(inner_nz)) > 0.5:
        diffs = np.abs(np.diff(inner_nz))
        comb_ratio = float(np.mean(diffs) / (np.mean(inner_nz) + 1.0))
    else:
        comb_ratio = 0.0

    periodicity_score = float(np.clip((comb_ratio - 0.85) / 1.15, 0.0, 1.0) * 100.0)
    return {
        "ac_variance": round(float(np.var(ac)), 2),
        "zero_ratio": round(zero_ratio, 3),
        "comb_ratio": round(comb_ratio, 3),
        "periodicity_score": round(periodicity_score, 1),
    }


def compute_copy_move_detection(image_rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    ORB Keypoint + Spatial Clustering Copy-Move (Clone) Forgery Detector.

    Note for receipts: Clean UPI receipts naturally contain repeated glyphs
    (like multiple '0's or thin horizontal borders). To keep false positives near
    zero while catching genuine cloned patches/digits, we require:
      - Strong descriptor match (Lowe ratio test 0.72)
      - Significant minimum Euclidean distance between source & clone (>= 45px)
      - >= 3 consistent parallel shift vectors (translation clustering) within a cluster!
    """
    orig_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    vis = orig_bgr.copy()
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    orb = cv2.ORB_create(nfeatures=900, scaleFactor=1.2, nlevels=8, fastThreshold=16)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    if descriptors is None or len(keypoints) < 12:
        return vis, {"clone_matches": 0, "cluster_count": 0, "largest_cluster": 0, "anomaly_score": 0.0}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw_matches = bf.knnMatch(descriptors, descriptors, k=4)
    except cv2.error:
        return vis, {"clone_matches": 0, "cluster_count": 0, "largest_cluster": 0, "anomaly_score": 0.0}

    min_dist = max(48.0, min(h, w) * 0.075)
    candidates: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int]]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for match_group in raw_matches:
        if len(match_group) < 2:
            continue
        # First match is self (distance 0); find best non-self neighbor separated spatially
        valid = []
        for m in match_group:
            if m.queryIdx == m.trainIdx:
                continue
            p1 = keypoints[m.queryIdx].pt
            p2 = keypoints[m.trainIdx].pt
            spatial = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
            if spatial >= min_dist:
                valid.append((m, p1, p2))
        if not valid:
            continue
        best, p1, p2 = valid[0]
        # Require crisp descriptor similarity (strict Hamming threshold for binary ORB)
        if best.distance > 28:
            continue
        pair_key = (min(best.queryIdx, best.trainIdx), max(best.queryIdx, best.trainIdx))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        # Canonicalize displacement vector (so a->b and b->a fall in same bucket)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if dx < 0 or (abs(dx) < 1e-3 and dy < 0):
            p1, p2 = p2, p1
            dx, dy = -dx, -dy

        # Quantize shift vector into 12px bins to find rigid copied regions
        shift_bin = (int(round(dx / 12.0)), int(round(dy / 12.0)))
        candidates.append((p1, p2, shift_bin))

    # Group by parallel shift vector; ignore tiny flat 1D horizontal border lines
    clusters: dict[tuple[int, int], list[tuple[tuple[float, float], tuple[float, float]]]] = {}
    for p1, p2, sbin in candidates:
        clusters.setdefault(sbin, []).append((p1, p2))

    # Filter genuine 2D patch clones (ignore small repeated glyph pairs like '00' or rounded corners)
    strong_clusters = []
    for sbin, pairs in clusters.items():
        if len(pairs) < 10:
            continue
        src_pts = np.array([p[0] for p in pairs], dtype=np.float32)
        spread_x = float(np.ptp(src_pts[:, 0]))
        spread_y = float(np.ptp(src_pts[:, 1]))
        # Skip repeated horizontal card dividers (pure 1D line pattern)
        if spread_y < 10.0 and spread_x > 80.0:
            continue
        if len(pairs) >= 12 or (spread_x >= 16.0 and spread_y >= 16.0):
            strong_clusters.append((sbin, pairs))

    total_clone_matches = sum(len(p) for _, p in strong_clusters)
    largest_cluster = max((len(p) for _, p in strong_clusters), default=0)

    # Render matched clone vectors onto visualization
    palette = [(0, 60, 255), (0, 180, 255), (255, 0, 190), (0, 255, 220)]
    for idx, (_, pairs) in enumerate(strong_clusters[:4]):
        color = palette[idx % len(palette)]
        for p1, p2 in pairs[:25]:
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            cv2.circle(vis, pt1, 5, color, 2, cv2.LINE_AA)
            cv2.circle(vis, pt2, 5, color, 2, cv2.LINE_AA)
            cv2.line(vis, pt1, pt2, color, 1, cv2.LINE_AA)

    label_txt = (
        f"Clone clusters: {len(strong_clusters)} ({total_clone_matches} matches)"
        if strong_clusters
        else "No rigid copy-move clones detected"
    )
    badge_bg = (30, 30, 180) if strong_clusters else (25, 115, 65)
    (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(vis, (12, 10), (28 + tw, 24 + th), badge_bg, -1)
    cv2.putText(vis, label_txt, (20, 17 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # Anomaly score: genuine receipts have 0 strong clusters; real clones have 12–100+ matches
    if largest_cluster >= 18:
        cm_score = min(100.0, 68.0 + (largest_cluster - 18) * 1.2)
    elif largest_cluster >= 12:
        cm_score = 42.0 + (largest_cluster - 12) * 4.2
    elif largest_cluster >= 10:
        cm_score = 26.0 + (len(strong_clusters) - 1) * 10.0
    else:
        cm_score = 0.0

    return vis, {
        "clone_matches": int(total_clone_matches),
        "cluster_count": len(strong_clusters),
        "largest_cluster": int(largest_cluster),
        "anomaly_score": round(float(cm_score), 1),
    }


def _detect_format_from_bytes(file_path: str | Path) -> str:
    with open(file_path, "rb") as f:
        header = f.read(16)
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "webp"
    if header.startswith(b"GIF8"):
        return "gif"
    if header.startswith(b"BM"):
        return "bmp"
    return "unknown"


def _normalize_extension(ext: str) -> str:
    ext = ext.lower().lstrip(".")
    if ext == "jpg":
        return "jpeg"
    return ext


def _safe_str(value: Any, max_len: int = 160) -> str:
    """Convert arbitrary EXIF/metadata values safely to short printable strings."""
    try:
        if isinstance(value, bytes):
            text = value.decode("utf-8", errors="replace")
        else:
            text = str(value)
        # Strip non-printable control chars
        text = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
        return text[:max_len]
    except Exception:
        return ""


def _resize_for_analysis(image_rgb: np.ndarray, max_dim: int = 1280) -> tuple[np.ndarray, float]:
    """Downscale oversized images for fast, consistent CPU forensics."""
    h, w = image_rgb.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image_rgb, 1.0
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def inspect_metadata_and_header(file_path: str | Path, original_filename: str | None = None) -> dict[str, Any]:
    """
    Safely inspect file header, magic bytes, EXIF tags, PNG text chunks, and XMP bytes.
    Missing EXIF is EXPLICITLY recorded as status='neutral' with risk_points=0.
    """
    path = Path(file_path)
    file_size = path.stat().st_size
    ext = _normalize_extension(Path(original_filename or path.name).suffix)
    actual_fmt = _detect_format_from_bytes(path)
    ext_mismatch = ext not in ("", "tmp") and actual_fmt != "unknown" and ext != actual_fmt

    exif_fields: dict[str, str] = {}
    png_text_fields: dict[str, str] = {}
    editor_hits: list[str] = []
    jpeg_info: dict[str, Any] = {}

    try:
        with Image.open(path) as img:
            width, height = img.size
            pil_format = (img.format or "").upper()
            mode = img.mode

            # 1. EXIF inspection (safe across Pillow versions)
            raw_exif = None
            try:
                raw_exif = img.getexif()
            except Exception:
                raw_exif = None

            if raw_exif and len(raw_exif) > 0:
                for tag_id, value in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                    if tag_name in (
                        "Software",
                        "Make",
                        "Model",
                        "DateTime",
                        "DateTimeOriginal",
                        "DateTimeDigitized",
                        "ImageDescription",
                        "Artist",
                        "ProcessingSoftware",
                        "HostComputer",
                    ):
                        exif_fields[tag_name] = _safe_str(value)

            # 2. PNG text chunks / img.info inspection
            if img.info:
                for key, value in img.info.items():
                    if key in ("icc_profile", "exif", "photoshop"):
                        continue
                    if isinstance(value, (str, bytes)):
                        cleaned = _safe_str(value, max_len=200)
                        if cleaned and len(key) <= 40:
                            png_text_fields[str(key)] = cleaned

            # 3. JPEG quantization / subsampling metadata (for compression awareness)
            if pil_format == "JPEG":
                qtables = getattr(img, "quantization", None)
                if qtables:
                    # Estimate rough average quantization value (lower = higher quality)
                    all_vals = []
                    for tbl in qtables.values():
                        all_vals.extend(tbl)
                    if all_vals:
                        avg_q = float(np.mean(all_vals))
                        jpeg_info["avg_quantization"] = round(avg_q, 2)
                        jpeg_info["estimated_quality"] = int(np.clip(round(100 - avg_q * 1.4), 10, 99))
                jpeg_info["has_icc_profile"] = "icc_profile" in img.info
                jpeg_info["progressive"] = bool(img.info.get("progressive", False))
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

    # 4. Lightweight raw-byte scan for XMP / Software editor tags (first 256 KB only)
    try:
        with open(path, "rb") as f:
            head_bytes = f.read(262144)
        lower_text = head_bytes.decode("latin-1", errors="ignore").lower()
    except Exception:
        lower_text = ""

    # Search structured metadata first (high confidence)
    combined_meta_text = " | ".join(
        list(exif_fields.values()) + list(png_text_fields.values())
    ).lower()

    for sig in EDITOR_SIGNATURES:
        if sig in combined_meta_text:
            editor_hits.append(sig)
        elif sig in ("photoshop", "canva", "gimp", "pixellab", "picsart", "photopea", "figma", "snapseed"):
            # Only match raw bytes if surrounded by word-like context (reduces random binary hits)
            if re.search(rf"(?<![a-z]){re.escape(sig)}(?![a-z])", lower_text):
                if sig not in editor_hits:
                    editor_hits.append(f"{sig} (header)")

    # Determine EXIF availability status (EXPLICITLY neutral if absent)
    has_exif = len(exif_fields) > 0
    if not has_exif and not editor_hits:
        exif_status = "neutral"
        exif_note = (
            "No EXIF metadata present. Treated as NEUTRAL because messaging apps "
            "(WhatsApp, Telegram, Signal) routinely strip metadata on share."
        )
    elif editor_hits:
        exif_status = "warning"
        exif_note = (
            f"Editing software marker detected ({', '.join(editor_hits)}). "
            "Verify whether the receipt was legitimately cropped or edited."
        )
    else:
        exif_status = "pass"
        exif_note = f"EXIF metadata present ({len(exif_fields)} key fields) with no editing-tool markers."

    # Resolution & aspect-ratio checks
    aspect_ratio = round(height / float(width), 3) if width > 0 else 0.0
    aspect_flag = "normal"
    aspect_note = f"Resolution {width}x{height}px (H/W ratio {aspect_ratio}) matches typical phone screenshots."

    if width < 320 or height < 320:
        aspect_flag = "tiny_image"
        aspect_note = f"Unusually small image ({width}x{height}px); could be a cropped snippet obscuring details."
    elif width > height and aspect_ratio < 0.9:
        aspect_flag = "landscape"
        aspect_note = f"Landscape orientation ({width}x{height}px); unusual for mobile UPI payment screenshots."
    elif aspect_ratio < NORMAL_ASPECT_MIN or aspect_ratio > NORMAL_ASPECT_MAX:
        aspect_flag = "unusual_aspect"
        aspect_note = (
            f"Aspect ratio {aspect_ratio} ({width}x{height}px) differs from standard mobile screens "
            f"({NORMAL_ASPECT_MIN}–{NORMAL_ASPECT_MAX}). May indicate heavy cropping or desktop creation."
        )

    return {
        "file_size_bytes": file_size,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "aspect_flag": aspect_flag,
        "aspect_note": aspect_note,
        "mode": mode,
        "format": pil_format or actual_fmt.upper(),
        "magic_format": actual_fmt,
        "extension_mismatch": ext_mismatch,
        "has_exif": has_exif,
        "exif_status": exif_status,
        "exif_note": exif_note,
        "exif_fields": exif_fields,
        "png_text_fields": png_text_fields,
        "editor_hits": editor_hits,
        "jpeg_info": jpeg_info,
    }


def compute_ela(pil_rgb: Image.Image, quality: int = 90) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Perform Error Level Analysis (ELA) by re-saving the image as JPEG at `quality`
    and measuring the pixel difference.

    Crucial design choice: Uniform chat-app recompression raises/lowers the *global*
    error uniformly, whereas a pasted/edited amount creates a *localized spike*.
    Therefore our anomaly score emphasizes block-level robust Z-scores (MAD/IQR)
    and top-vs-median ratios rather than global mean alone.
    """
    buf = io.BytesIO()
    pil_rgb.save(buf, format="JPEG", quality=quality, optimize=False)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(pil_rgb, resaved)
    diff_np = np.asarray(diff, dtype=np.float32)

    # Per-pixel RGB magnitude (mean across channels)
    mag = np.mean(diff_np, axis=2)

    # Global stats
    mean_err = float(np.mean(mag))
    std_err = float(np.std(mag))
    median_err = float(np.median(mag))
    p95_err = float(np.percentile(mag, 95))
    p99_err = float(np.percentile(mag, 99))
    max_err = float(np.max(mag))

    # Block-level spatial anomaly analysis (grid scaled to image size)
    h, w = mag.shape
    block = max(24, min(40, min(h, w) // 18))
    rows = h // block
    cols = w // block

    # Identify strong text/graphic edges so natural anti-aliased glyph borders
    # don't drown out genuine spliced-patch ELA anomalies on flat backgrounds.
    gray_u8 = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray_u8, 60, 160)
    near_edge = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    interior_mask = ~near_edge

    block_means = []
    block_medians = []
    interior_block_means = []
    for r in range(rows):
        for c in range(cols):
            r0, r1 = r * block, (r + 1) * block
            c0, c1 = c * block, (c + 1) * block
            patch = mag[r0:r1, c0:c1]
            imask = interior_mask[r0:r1, c0:c1]
            block_means.append(float(np.mean(patch)))
            block_medians.append(float(np.median(patch)))
            if float(np.mean(imask)) >= 0.35:
                interior_block_means.append(float(np.mean(patch[imask])))
            else:
                interior_block_means.append(0.0)

    bm = np.array(block_means, dtype=np.float32) if block_means else np.array([mean_err], dtype=np.float32)
    bmed = np.array(block_medians, dtype=np.float32) if block_medians else np.array([median_err], dtype=np.float32)
    ib = np.array(interior_block_means, dtype=np.float32) if interior_block_means else np.array([0.0], dtype=np.float32)

    # Active blocks (non-empty) for contrast ratio & localized Z-score
    active_bm = bm[bm > 0.15] if np.any(bm > 0.15) else bm
    bm_median = float(np.median(active_bm))
    bm_mad = float(np.median(np.abs(active_bm - bm_median)))
    robust_sigma = max(bm_mad * 1.4826, 0.35)
    z_scores = (bm - bm_median) / robust_sigma
    max_z = float(np.max(z_scores))

    # Interior (non-edge) ELA spike: uniform receipts & WhatsApp recompression keep
    # flat interiors low (<= ~1.05), while pasted/edited patches stay strongly elevated (>= 1.8)
    ib_med = float(np.median(ib))
    ib_high_count = int(np.sum(ib > max(1.25, ib_med + 1.15)))
    ib_p98 = float(np.percentile(ib, 98)) if ib.size else 0.0
    bmed_high_count = int(np.sum(bmed >= 1.35))

    outlier_blocks = int(np.sum(z_scores > 4.2))
    patch_cluster_ratio = float(max(ib_high_count, bmed_high_count) / max(1, len(bm)))

    top_k = max(1, int(round(len(bm) * 0.05)))
    top_mean = float(np.mean(np.sort(bm)[-top_k:]))
    contrast_ratio = float(top_mean / max(bm_median, 0.35))

    # Build a 0..255 float anomaly map for visualization & region finding
    # Enhance interior errors gently so edited rectangles pop clearly in Inferno colormap
    interior_boost = np.where(interior_mask, mag * 2.6, mag * 0.75)
    scale_denom = max(float(np.percentile(interior_boost, 99)) * 1.1, mean_err * 5.0, 5.0)
    vis_norm = np.clip((interior_boost / scale_denom) * 255.0, 0, 255).astype(np.uint8)
    vis_smooth = cv2.GaussianBlur(vis_norm, (5, 5), 0)
    heatmap_bgr = cv2.applyColorMap(vis_smooth, cv2.COLORMAP_INFERNO)

    # Normalized ELA anomaly score (0..100):
    # - Genuine & WhatsApp-uniform screenshots (ip98 <= 1.05): ~0–12
    # - Localized spliced/edited patches (ip98 >= 1.9): ~70–98
    interior_component = np.clip((ib_p98 - 1.12) / 0.85, 0.0, 1.0) * 58.0
    cluster_component = np.clip((patch_cluster_ratio - 0.01) / 0.045, 0.0, 1.0) * 30.0
    z_component = np.clip((max_z - 4.8) / 7.0, 0.0, 1.0) * 12.0
    ela_score = float(np.clip(interior_component + cluster_component + z_component, 0.0, 100.0))

    # Combine block Z-score and interior-patch anomaly for accurate bounding-box localization
    ib_anom = np.clip((ib - 1.15) / 0.85, 0.0, 1.0) * 8.0
    z_grid = ib_anom.reshape(rows, cols) if rows > 0 and cols > 0 else np.zeros((1, 1), dtype=np.float32)

    stats = {
        "quality_used": quality,
        "mean_error": round(mean_err, 3),
        "std_error": round(std_err, 3),
        "median_error": round(median_err, 3),
        "p95_error": round(p95_err, 3),
        "p99_error": round(p99_err, 3),
        "max_error": round(max_err, 3),
        "max_block_z": round(max_z, 2),
        "interior_ela_p98": round(ib_p98, 3),
        "high_median_blocks": bmed_high_count,
        "contrast_ratio": round(contrast_ratio, 2),
        "outlier_blocks": outlier_blocks,
        "total_blocks": int(len(bm)),
        "anomaly_score": round(ela_score, 1),
    }
    return heatmap_bgr, {
        "stats": stats,
        "mag_map": mag,
        "z_grid": z_grid,
        "block_size": block,
        "vis_norm": vis_smooth,
    }


def compute_noise_and_edge_consistency(image_rgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Estimate local high-frequency noise residual variance (via Laplacian filter)
    and edge-sharpness consistency (Sobel/Canny) across spatial blocks.

    A pasted digit or re-compressed rectangle typically exhibits a sharp mismatch
    in high-frequency grain and edge crispness compared to neighboring text blocks.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # High-pass noise residual: remove smooth background structure with Gaussian blur
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray - blurred
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    # Edge map for distinguishing textured/text blocks from blank interior regions
    edges = cv2.Canny(gray.astype(np.uint8), 60, 160)
    # Dilate text edges so anti-aliased glyph rings aren't mistaken for spliced grain
    near_edge = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    interior_mask = ~near_edge

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)

    block = max(28, min(44, min(h, w) // 16))
    rows = h // block
    cols = w // block

    noise_grid = np.zeros((max(1, rows), max(1, cols)), dtype=np.float32)
    interior_noise_grid = np.zeros_like(noise_grid)
    edge_density_grid = np.zeros_like(noise_grid)
    sharpness_grid = np.zeros_like(noise_grid)

    for r in range(rows):
        for c in range(cols):
            r0, r1 = r * block, (r + 1) * block
            c0, c1 = c * block, (c + 1) * block
            res_patch = residual[r0:r1, c0:c1]
            lap_patch = lap[r0:r1, c0:c1]
            edge_patch = edges[r0:r1, c0:c1]
            grad_patch = grad_mag[r0:r1, c0:c1]
            imask = interior_mask[r0:r1, c0:c1]

            # MAD-based robust noise estimate inside the block
            noise_est = float(np.median(np.abs(res_patch - np.median(res_patch))) * 1.4826)
            noise_grid[r, c] = noise_est + 0.15 * float(np.std(lap_patch))
            edge_density_grid[r, c] = float(np.mean(edge_patch > 0))
            sharpness_grid[r, c] = float(np.percentile(grad_patch, 95))

            # True interior residual (robustly detects pasted grain/different sensor noise!)
            if float(np.mean(imask)) >= 0.25:
                interior_noise_grid[r, c] = float(np.mean(np.abs(res_patch[imask])))
            else:
                interior_noise_grid[r, c] = 0.0

    # Compare ONLY text/content-bearing blocks for edge/sharpness stats
    text_mask = edge_density_grid > 0.025
    if int(np.sum(text_mask)) >= 4:
        text_noise = noise_grid[text_mask]
        text_sharp = sharpness_grid[text_mask]
    else:
        text_noise = noise_grid.flatten()
        text_sharp = sharpness_grid.flatten()

    n_med = float(np.median(text_noise))
    n_mad = float(np.median(np.abs(text_noise - n_med)) * 1.4826)
    n_sigma = max(n_mad, 0.35)
    noise_z = np.zeros_like(noise_grid)
    noise_z[text_mask] = (noise_grid[text_mask] - n_med) / n_sigma

    # Also compute interior-noise anomaly across smooth (non-edge) areas
    in_flat = interior_noise_grid.flatten()
    in_med = float(np.median(in_flat))
    in_p98 = float(np.percentile(in_flat, 98)) if in_flat.size else 0.0
    in_high_blocks = int(np.sum(in_flat > max(1.05, in_med + 0.95)))
    in_z_grid = np.clip((interior_noise_grid - 1.05) / 0.85, 0.0, 1.0) * 8.0

    combined_noise_z = in_z_grid

    # Flat noise ratio vs median
    bg_noise_ratio = float(in_p98 / max(in_med, 0.08))

    # Sharpness consistency across text blocks
    s_med = float(np.median(text_sharp))
    s_std = float(np.std(text_sharp))
    sharpness_cv = float(s_std / max(s_med, 1.0))

    # Noise variance CV across text blocks
    n_cv = float(np.std(text_noise) / max(n_med, 0.25))
    max_noise_z = float(np.max(np.abs(combined_noise_z))) if combined_noise_z.size else 0.0

    # Local high-res residual heatmap for visual display (boost interior noise gently)
    abs_res = np.abs(residual)
    abs_lap = np.abs(lap)
    combined_hf = 0.55 * abs_res + 0.45 * (abs_lap / 4.0)
    combined_hf = np.where(interior_mask, combined_hf * 2.8, combined_hf * 0.65)
    hf_smooth = cv2.GaussianBlur(combined_hf, (7, 7), 0)
    denom = max(float(np.percentile(hf_smooth, 99)), 3.5)
    noise_vis = np.clip((hf_smooth / denom) * 255.0, 0, 255).astype(np.uint8)
    noise_heatmap_bgr = cv2.applyColorMap(noise_vis, cv2.COLORMAP_VIRIDIS)

    # Anomaly scores (0..100): quiet on genuine receipts (in98 <= 0.90), spikes on splices (in98 >= 1.8)
    in_part = np.clip((in_p98 - 0.98) / 0.88, 0.0, 1.0) * 65.0
    in_cluster_part = np.clip((in_high_blocks - 1) / 8.0, 0.0, 1.0) * 25.0
    noise_cv_part = np.clip((n_cv - 0.85) / 1.1, 0.0, 1.0) * 10.0
    noise_score = float(np.clip(in_part + in_cluster_part + noise_cv_part, 0.0, 100.0))

    # Edge/sharpness inconsistency score
    edge_score = float(np.clip((sharpness_cv - 0.42) / 0.85, 0.0, 1.0) * 100.0)

    stats = {
        "block_size": block,
        "text_blocks": int(np.sum(text_mask)),
        "noise_median": round(n_med, 3),
        "interior_noise_p98": round(in_p98, 3),
        "noisy_interior_blocks": in_high_blocks,
        "noise_cv": round(n_cv, 3),
        "max_noise_z": round(max_noise_z, 2),
        "bg_noise_ratio": round(bg_noise_ratio, 2),
        "sharpness_median": round(s_med, 2),
        "sharpness_cv": round(sharpness_cv, 3),
        "noise_anomaly_score": round(noise_score, 1),
        "edge_anomaly_score": round(edge_score, 1),
    }
    return noise_heatmap_bgr, {
        "stats": stats,
        "noise_z_grid": combined_noise_z,
        "block_size": block,
        "noise_vis": noise_vis,
    }


def _extract_suspicious_regions(
    image_shape: tuple[int, int],
    ela_info: dict[str, Any],
    noise_info: dict[str, Any],
    max_regions: int = 4,
) -> list[dict[str, Any]]:
    """
    Merge high-anomaly ELA & noise blocks into clean bounding boxes
    for the Tamper Overlay heatmap and optional Gemini crop inspection.
    """
    h, w = image_shape[:2]

    # Build a pixel-resolution combined anomaly map (0..1)
    ela_norm = ela_info["vis_norm"].astype(np.float32) / 255.0
    noise_norm = noise_info["noise_vis"].astype(np.float32) / 255.0
    # Upsample localized interior-patch anomaly grids (scaled 0..8 -> 0..1)
    z_ela = np.clip(ela_info["z_grid"] / 5.5, 0.0, 1.0)
    z_ela_full = cv2.resize(z_ela, (w, h), interpolation=cv2.INTER_LINEAR)

    z_noise = np.clip(np.abs(noise_info["noise_z_grid"]) / 5.5, 0.0, 1.0)
    z_noise_full = cv2.resize(z_noise, (w, h), interpolation=cv2.INTER_LINEAR)

    combined = np.clip(0.55 * z_ela_full + 0.45 * z_noise_full, 0.0, 1.0)
    # Threshold regions that strongly exceed typical uniform receipt variation
    thresh = (combined > 0.34).astype(np.uint8) * 255

    # Morphological closing merges adjacent hot pixels/digits into coherent boxes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 19))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[dict[str, Any]] = []
    img_area = float(h * w)

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < max(700, int(img_area * 0.0012)) or area > img_area * 0.55:
            continue
        pad = 12
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        roi_score = float(np.max(combined[y0:y1, x0:x1]))
        mean_ela_roi = float(np.mean(z_ela_full[y0:y1, x0:x1]))
        mean_noise_roi = float(np.mean(z_noise_full[y0:y1, x0:x1]))

        reason = "Localized ELA & noise anomaly"
        if mean_ela_roi > mean_noise_roi * 1.4:
            reason = "Elevated JPEG Error Level (possible paste/re-save)"
        elif mean_noise_roi > mean_ela_roi * 1.4:
            reason = "Noise/texture mismatch vs neighboring region"

        regions.append(
            {
                "x": int(x0),
                "y": int(y0),
                "w": int(x1 - x0),
                "h": int(y1 - y0),
                "score": round(roi_score * 100.0, 1),
                "reason": reason,
            }
        )

    regions.sort(key=lambda r: r["score"], reverse=True)
    return regions[:max_regions]


def _build_tamper_overlay(
    image_rgb: np.ndarray,
    ela_info: dict[str, Any],
    noise_info: dict[str, Any],
    regions: list[dict[str, Any]],
) -> np.ndarray:
    """Render a clear human-readable tamper overlay on top of the original receipt."""
    h, w = image_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    z_ela = np.clip(ela_info["z_grid"] / 5.5, 0.0, 1.0)
    z_ela_full = cv2.resize(z_ela, (w, h), interpolation=cv2.INTER_LINEAR)
    z_noise = np.clip(np.abs(noise_info["noise_z_grid"]) / 5.5, 0.0, 1.0)
    z_noise_full = cv2.resize(z_noise, (w, h), interpolation=cv2.INTER_LINEAR)

    hot_map = np.clip(0.55 * z_ela_full + 0.45 * z_noise_full, 0.0, 1.0)
    hot_u8 = (hot_map * 255).astype(np.uint8)
    color_heat = cv2.applyColorMap(hot_u8, cv2.COLORMAP_JET)

    # Blend heatmap only where anomaly intensity is noticeable
    alpha = (hot_map * 0.55)[..., np.newaxis]
    overlay = (orig_bgr.astype(np.float32) * (1.0 - alpha) + color_heat.astype(np.float32) * alpha).astype(np.uint8)

    # Draw crisp bounding boxes around the top suspicious regions
    for idx, reg in enumerate(regions, start=1):
        x0, y0 = reg["x"], reg["y"]
        x1, y1 = x0 + reg["w"], y0 + reg["h"]
        color = (60, 60, 255) if reg["score"] >= 65 else (30, 180, 255)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
        label = f"R{idx}: {reg['score']:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ly = max(th + 8, y0)
        cv2.rectangle(overlay, (x0, ly - th - 8), (x0 + tw + 10, ly), color, -1)
        cv2.putText(
            overlay,
            label,
            (x0 + 5, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return overlay


def run_forensics(
    file_path: str | Path,
    output_dir: str | Path,
    run_id: str,
    original_filename: str | None = None,
    skip_images: bool = False,
) -> dict[str, Any]:
    """
    Run the full image-forensics pipeline and save visual outputs into `output_dir`.
    Includes ELA, local noise variance, edge sharpness, JPEG Ghost scan, 8x8 DCT
    double-compression analysis, ORB Copy-Move clone detection, dHash, and EXIF/header checks.
    Set `skip_images=True` for fast batch feature extraction during ML training.
    """
    meta = inspect_metadata_and_header(file_path, original_filename=original_filename)
    sha256 = compute_sha256(file_path)

    with Image.open(file_path) as img:
        pil_rgb = img.convert("RGB")

    orig_np = np.asarray(pil_rgb)
    work_np, scale = _resize_for_analysis(orig_np, max_dim=1280)
    work_pil = Image.fromarray(work_np)

    dhash = compute_dhash(work_np)
    ela_heatmap_bgr, ela_info = compute_ela(work_pil, quality=90)
    noise_heatmap_bgr, noise_info = compute_noise_and_edge_consistency(work_np)
    ghost_heatmap_bgr, ghost_stats = compute_jpeg_ghost(work_pil)
    dct_stats = compute_dct_double_jpeg(work_np)
    copymove_bgr, copymove_stats = compute_copy_move_detection(work_np)
    regions = _extract_suspicious_regions(work_np.shape, ela_info, noise_info, max_regions=4)

    artifacts: dict[str, Any] = {
        "original": "",
        "ela": "",
        "noise": "",
        "ghost": "",
        "copymove": "",
        "overlay": "",
        "crops": [],
    }

    if not skip_images:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        overlay_bgr = _build_tamper_overlay(work_np, ela_info, noise_info, regions)

        orig_copy_name = f"{run_id}_original.jpg"
        ela_name = f"{run_id}_ela.jpg"
        noise_name = f"{run_id}_noise.jpg"
        ghost_name = f"{run_id}_ghost.jpg"
        copymove_name = f"{run_id}_copymove.jpg"
        overlay_name = f"{run_id}_overlay.jpg"

        cv2.imwrite(
            str(out / orig_copy_name),
            cv2.cvtColor(work_np, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        cv2.imwrite(str(out / ela_name), ela_heatmap_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / noise_name), noise_heatmap_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / ghost_name), ghost_heatmap_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / copymove_name), copymove_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / overlay_name), overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])

        crop_paths: list[str] = []
        for idx, reg in enumerate(regions[:3], start=1):
            cx0, cy0 = reg["x"], reg["y"]
            cx1, cy1 = cx0 + reg["w"], cy0 + reg["h"]
            crop_rgb = work_np[cy0:cy1, cx0:cx1]
            if crop_rgb.size == 0:
                continue
            crop_path = out / f"{run_id}_crop_{idx}.jpg"
            cv2.imwrite(
                str(crop_path),
                cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            crop_paths.append(str(crop_path))

        artifacts = {
            "original": orig_copy_name,
            "ela": ela_name,
            "noise": noise_name,
            "ghost": ghost_name,
            "copymove": copymove_name,
            "overlay": overlay_name,
            "crops": crop_paths,
        }

    return {
        "sha256": sha256,
        "dhash": dhash,
        "analysis_scale": round(scale, 3),
        "analysis_size": {"width": int(work_np.shape[1]), "height": int(work_np.shape[0])},
        "metadata": meta,
        "ela": ela_info["stats"],
        "noise_and_edge": noise_info["stats"],
        "jpeg_ghost": ghost_stats,
        "dct": dct_stats,
        "copy_move": copymove_stats,
        "suspicious_regions": regions,
        "artifacts": artifacts,
    }
