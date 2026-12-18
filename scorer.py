"""
scorer.py — Hybrid Explainable Risk Scoring Engine & Audit Report Builder for FakeReceipt.

Combines:
  1. Image forensics (ELA, local noise variance, edge sharpness, JPEG Ghost, DCT, Copy-Move)
  2. Metadata & header integrity (missing EXIF EXPLICITLY neutral!)
  3. Text geometry (baseline shifts, font-size jumps, ink-density mismatch)
  4. OCR & schema rule checks (amount mismatch, expected amount, timestamp, VPA, UTR)
  5. Duplicate / Replay check (SHA-256, perceptual dHash, duplicate UTR vs SQLite history)
  6. Local AI Classifier probability fusion (pure-NumPy calibrated Logistic Regression)

Outputs a transparent 0–100 decision-support risk score (Low / Medium / High),
fusion formula, sub-scores, itemized audit checklist, and CSV report builder.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

DISCLAIMER = (
    "DISCLAIMER: FakeReceipt produces a decision-support risk score based on heuristic image "
    "forensics, local ML probability, and OCR rule checks. It is NOT legal proof or bank "
    "verification. Always confirm received funds directly in your official bank statement or UPI app."
)


def _classify_band(score: float) -> tuple[str, str]:
    if score < 35:
        return "Low", "low"
    if score < 65:
        return "Medium", "medium"
    return "High", "high"


def compute_risk_score(
    forensics_res: dict[str, Any],
    ocr_res: dict[str, Any],
    filename: str = "receipt",
    expected_amount: float | None = None,
    ml_prediction: dict[str, Any] | None = None,
    replay_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate all forensic, rule, replay, and local AI signals into a 0–100 risk score."""
    meta = forensics_res["metadata"]
    ela = forensics_res["ela"]
    noise_edge = forensics_res["noise_and_edge"]
    ghost = forensics_res.get("jpeg_ghost", {"anomaly_score": 0.0, "ghost_ratio": 1.0, "dominant_quality": 90})
    dct = forensics_res.get("dct", {"periodicity_score": 0.0, "comb_ratio": 0.0})
    copymove = forensics_res.get("copy_move", {"anomaly_score": 0.0, "cluster_count": 0, "clone_matches": 0})
    rules = ocr_res["rules"]
    geometry = ocr_res["geometry"]

    checklist: list[dict[str, Any]] = []

    # ── 1. Image Forensics Sub-score ──
    ela_anom = float(ela["anomaly_score"])
    noise_anom = float(noise_edge["noise_anomaly_score"])
    edge_anom = float(noise_edge["edge_anomaly_score"])
    ghost_anom = float(ghost.get("anomaly_score", 0.0))
    cm_anom = float(copymove.get("anomaly_score", 0.0))
    dct_anom = float(dct.get("periodicity_score", 0.0))

    ela_pts = round(ela_anom * 0.40, 1)
    noise_pts = round(noise_anom * 0.30, 1)
    edge_pts = round(edge_anom * 0.08, 1)
    ghost_pts = round(ghost_anom * 0.18, 1)
    cm_pts = round(cm_anom * 0.68, 1)  # Strong rigid clone clusters are a major tamper signal
    dct_pts = round(dct_anom * 0.08, 1)

    forensics_subtotal = min(82.0, ela_pts + noise_pts + edge_pts + ghost_pts + cm_pts + dct_pts)

    ela_status = "fail" if ela_anom >= 52 else ("warning" if ela_anom >= 30 else "pass")
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "Error Level Analysis (ELA)",
            "status": ela_status,
            "points": ela_pts,
            "value": f"Score {ela_anom:.1f}/100 (Z={ela['max_block_z']}, ip98={ela.get('interior_ela_p98', 0)})",
            "note": (
                "Strong localized JPEG error-level spike detected; possible edited/spliced patch."
                if ela_status == "fail"
                else (
                    "Mild localized compression difference detected; inspect highlighted heatmap areas."
                    if ela_status == "warning"
                    else "Compression error levels are spatially uniform (consistent with single save or uniform app recompression)."
                )
            ),
        }
    )

    noise_status = "fail" if noise_anom >= 52 else ("warning" if noise_anom >= 28 else "pass")
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "Local Noise Variance",
            "status": noise_status,
            "points": noise_pts,
            "value": f"Score {noise_anom:.1f}/100 (in98={noise_edge.get('interior_noise_p98', 0)}, CV={noise_edge['noise_cv']})",
            "note": (
                "High-frequency noise residual differs sharply between regions (typical of copy-paste splicing)."
                if noise_status == "fail"
                else (
                    "Moderate noise variation detected across content blocks."
                    if noise_status == "warning"
                    else "Noise texture across smooth and text regions is consistent."
                )
            ),
        }
    )

    ghost_status = "fail" if ghost_anom >= 55 else ("warning" if ghost_anom >= 32 else "pass")
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "JPEG Ghost Analysis",
            "status": ghost_status,
            "points": ghost_pts,
            "value": f"Score {ghost_anom:.1f}/100 (Ratio={ghost.get('ghost_ratio', 1.0)}×, Dom Q={ghost.get('dominant_quality', 90)})",
            "note": (
                "Multi-quality scan shows a region with a distinct JPEG compression history (possible splice)."
                if ghost_status == "fail"
                else (
                    "Mild cross-quality residual divergence found; review the JPEG Ghost map."
                    if ghost_status == "warning"
                    else "Consistent compression error curve across JPEG quality levels 60–94."
                )
            ),
        }
    )

    cm_status = "fail" if cm_anom >= 55 else ("warning" if cm_anom >= 20 else "pass")
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "Copy-Move Clone Detection (ORB)",
            "status": cm_status,
            "points": cm_pts,
            "value": f"{copymove.get('cluster_count', 0)} clusters ({copymove.get('clone_matches', 0)} matches)",
            "note": (
                "Rigid duplicated region(s) detected inside the same receipt — inspect the Copy-Move layer."
                if cm_status == "fail"
                else (
                    "Small cluster of matching parallel keypoints detected; verify on the Copy-Move tab."
                    if cm_status == "warning"
                    else "No significant rigid copy-move cloned patches detected."
                )
            ),
        }
    )

    dct_status = "warning" if dct_anom >= 55 else "pass"
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "8×8 DCT Compression Periodicity",
            "status": dct_status,
            "points": dct_pts,
            "value": f"Score {dct_anom:.1f}/100 (Comb={dct.get('comb_ratio', 0)})",
            "note": (
                "Periodic AC coefficient dips suggest possible double-JPEG re-saving."
                if dct_status == "warning"
                else "No unusual double-quantization periodicity in sampled DCT blocks."
            ),
        }
    )

    edge_status = "fail" if edge_anom >= 60 else ("warning" if edge_anom >= 35 else "pass")
    checklist.append(
        {
            "category": "Image Forensics",
            "label": "Edge Sharpness Consistency",
            "status": edge_status,
            "points": edge_pts,
            "value": f"Score {edge_anom:.1f}/100 (Sharpness CV={noise_edge['sharpness_cv']})",
            "note": (
                "Sharpness varies strongly across text blocks (blurred original vs crisp pasted text)."
                if edge_status == "fail"
                else (
                    "Some sharpness variation between text regions."
                    if edge_status == "warning"
                    else "Edge gradients across text regions are uniform."
                )
            ),
        }
    )

    # ── 2. Metadata & Header Integrity (Missing EXIF = NEUTRAL, 0 pts!) ──
    meta_pts = 0.0
    exif_points = 18.0 if meta["exif_status"] == "warning" else 0.0
    meta_pts += exif_points

    checklist.append(
        {
            "category": "Metadata & Header",
            "label": "EXIF & Editing Software Markers",
            "status": meta["exif_status"],
            "points": exif_points,
            "value": (
                ", ".join(meta["editor_hits"])
                if meta["editor_hits"]
                else ("No EXIF (Neutral)" if not meta["has_exif"] else f"{len(meta['exif_fields'])} EXIF tags")
            ),
            "note": meta["exif_note"],
        }
    )

    aspect_pts, aspect_status = 0.0, "pass"
    if meta["aspect_flag"] == "tiny_image":
        aspect_pts, aspect_status = 12.0, "warning"
    elif meta["aspect_flag"] == "landscape":
        aspect_pts, aspect_status = 10.0, "warning"
    elif meta["aspect_flag"] == "unusual_aspect":
        aspect_pts, aspect_status = 6.0, "warning"
    meta_pts += aspect_pts

    checklist.append(
        {
            "category": "Metadata & Header",
            "label": "Resolution & Aspect Ratio",
            "status": aspect_status,
            "points": aspect_pts,
            "value": f"{meta['width']}x{meta['height']}px ({meta['aspect_ratio']})",
            "note": meta["aspect_note"],
        }
    )

    ext_pts = 10.0 if meta["extension_mismatch"] else 0.0
    meta_pts += ext_pts
    checklist.append(
        {
            "category": "Metadata & Header",
            "label": "File Signature vs Extension",
            "status": "warning" if meta["extension_mismatch"] else "pass",
            "points": ext_pts,
            "value": f"Actual: {meta['magic_format'].upper()} ({meta['format']})",
            "note": (
                "File extension does not match internal image magic bytes (possible re-export/renaming)."
                if meta["extension_mismatch"]
                else "File header magic bytes match the file type."
            ),
        }
    )

    # ── 3. Duplicate / Replay Check (SQLite History) ──
    replay_pts = 0.0
    if replay_info is not None:
        if replay_info.get("is_alert"):
            replay_pts = float(replay_info.get("points", 20))
            r_status = "fail"
        elif replay_info.get("is_duplicate"):
            r_status = "neutral"
        else:
            r_status = "pass"
        checklist.append(
            {
                "category": "Replay Guard",
                "label": "Duplicate / Replayed Receipt Check",
                "status": r_status,
                "points": replay_pts,
                "value": replay_info.get("match_type", "none").replace("_", " ").title(),
                "note": replay_info.get("note", ""),
            }
        )

    # ── 4. OCR, Rules & Text Geometry ──
    geometry_pts = 0.0
    rules_pts = 0.0
    for r in rules:
        pts = float(r.get("points", 0))
        cat = "Text Geometry" if r["id"] == "text_geometry" else "OCR & Rules"
        if r["id"] == "text_geometry":
            geometry_pts += pts
        else:
            rules_pts += pts
        checklist.append(
            {
                "category": cat,
                "label": r["label"],
                "status": r["status"],
                "points": round(pts, 1),
                "value": r["value"],
                "note": r["note"],
            }
        )

    raw_heuristic = (
        forensics_subtotal
        + min(30.0, meta_pts)
        + min(34.0, geometry_pts)
        + min(60.0, rules_pts)
        + replay_pts
    )

    categories_flagged = set()
    if ela_anom >= 45 or noise_anom >= 48 or cm_anom >= 50 or ghost_anom >= 55:
        categories_flagged.add("forensics")
    if meta["editor_hits"]:
        categories_flagged.add("metadata")
    if geometry.get("anomaly_score", 0) >= 35:
        categories_flagged.add("geometry")
    if any(r["status"] == "fail" and r["id"] != "text_geometry" for r in rules):
        categories_flagged.add("rules")
    if replay_pts > 0:
        categories_flagged.add("replay")

    if len(categories_flagged) >= 2:
        raw_heuristic += 10.0 * (len(categories_flagged) - 1)

    heuristic_score = int(round(max(0.0, min(100.0, raw_heuristic))))

    # ── 5. Hybrid Ensemble Fusion (Heuristic + Local AI ML Classifier) ──
    ml_available = bool(ml_prediction and ml_prediction.get("available"))
    if ml_available:
        ml_prob = float(ml_prediction["probability"])
        # Preserve expected-amount mismatch & replay alerts even if image pixels look genuine
        if expected_amount is not None and any(r["id"] == "expected_amount" and r["status"] == "fail" for r in rules):
            fused = max(heuristic_score, 0.72 * heuristic_score + 0.28 * ml_prob)
        elif replay_pts > 0:
            fused = max(heuristic_score, 0.75 * heuristic_score + 0.25 * ml_prob)
        else:
            fused = 0.65 * heuristic_score + 0.35 * ml_prob
        fusion_formula = f"0.65 × Heuristic ({heuristic_score}) + 0.35 × Local AI ({ml_prob:.1f}%)"
    else:
        ml_prob = 0.0
        fused = float(heuristic_score)
        fusion_formula = f"Heuristic Only ({heuristic_score}) — Local AI model unavailable"

    final_score = int(round(max(0.0, min(100.0, fused))))
    band, band_key = _classify_band(final_score)

    top_reasons = [item for item in checklist if item["status"] in ("fail", "warning") and item["points"] > 0]
    top_reasons.sort(key=lambda x: x["points"], reverse=True)

    if band_key == "low":
        summary = (
            "No strong visual tampering, clone artifacts, or rule violations detected. "
            "Always still confirm received funds inside your bank/UPI app."
        )
    elif band_key == "medium":
        lead = top_reasons[0]["label"] if top_reasons else "Moderate ML signal"
        summary = (
            f"Moderate risk signals detected (led by: {lead}). "
            "Do NOT rely on this screenshot alone — verify the UTR inside your bank statement."
        )
    else:
        leads = ", ".join(r["label"] for r in top_reasons[:2]) or "Multiple AI & forensic anomalies"
        summary = (
            f"High fraud risk indicators detected ({leads}). "
            "Treat this screenshot as suspicious and verify directly with your bank/PSP."
        )

    sub_scores = {
        "image_forensics": int(round(min(100.0, max(ela_anom * 0.45 + noise_anom * 0.30 + ghost_anom * 0.15 + edge_anom * 0.10, cm_anom * 0.9)))),
        "metadata_header": int(round(min(100.0, (meta_pts / 30.0) * 100.0))),
        "text_geometry": int(round(min(100.0, float(geometry.get("anomaly_score", 0.0))))),
        "ocr_rules": int(round(min(100.0, (rules_pts / 55.0) * 100.0))),
        "ml_probability": int(round(ml_prob)) if ml_available else 0,
    }

    return {
        "filename": filename,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_amount": expected_amount,
        "heuristic_score": heuristic_score,
        "fusion_formula": fusion_formula,
        "risk_score": final_score,
        "risk_band": band,
        "risk_key": band_key,
        "summary": summary,
        "sub_scores": sub_scores,
        "corroborated_categories": sorted(categories_flagged),
        "checklist": checklist,
        "disclaimer": DISCLAIMER,
    }


def report_to_csv(report: dict[str, Any]) -> str:
    """Convert a full analysis report into a flat, audit-friendly CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["FakeReceipt Audit Report", report.get("generated_at", "")])
    writer.writerow(["Disclaimer", DISCLAIMER])
    writer.writerow([])
    writer.writerow(["File", report.get("filename", "")])
    writer.writerow(["SHA-256", report.get("forensics", {}).get("sha256", "")])
    writer.writerow(["dHash (Perceptual)", report.get("forensics", {}).get("dhash", "")])
    writer.writerow(["Final Risk Score (0-100)", report.get("risk_score", 0)])
    writer.writerow(["Risk Band", report.get("risk_band", "")])
    writer.writerow(["Heuristic Score", report.get("heuristic_score", 0)])
    ml = report.get("ml_prediction", {})
    writer.writerow(["Local AI ML Probability %", ml.get("probability", "N/A") if ml.get("available") else "N/A"])
    writer.writerow(["Fusion Formula", report.get("fusion_formula", "")])
    writer.writerow(["Summary", report.get("summary", "")])
    writer.writerow(["OCR Engine / Field Source", report.get("ocr", {}).get("field_source", "")])
    writer.writerow([])

    writer.writerow(["Extracted Field", "Value"])
    fields = report.get("ocr", {}).get("fields", {})
    for key in ("amount", "payee", "date_time", "upi_handle", "utr", "status"):
        writer.writerow([key, fields.get(key, "")])
    writer.writerow([])

    writer.writerow(["Category", "Check", "Status", "Risk Points", "Measured Value", "Explanation"])
    for item in report.get("checklist", []):
        writer.writerow(
            [
                item.get("category", ""),
                item.get("label", ""),
                item.get("status", "").upper(),
                item.get("points", 0),
                item.get("value", ""),
                item.get("note", ""),
            ]
        )

    return buf.getvalue()
