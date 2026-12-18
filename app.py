"""
app.py — Flask Web Server for FakeReceipt (AI-Powered UPI Screenshot Fraud Detector).

Routes:
  GET    /                         — Mobile-first glassmorphism web dashboard
  GET    /api/status               — System status (OCR, Gemini hook, ML model, DB stats)
  GET    /api/samples              — List synthetic demo receipts from samples/manifest.json
  GET    /samples/<filename>       — Serve synthetic sample image
  GET    /artifacts/<filename>     — Serve ELA/noise/ghost/copymove/overlay images
  POST   /api/analyze              — Full single-receipt forensic + ML + rule + replay analysis
  POST   /api/batch                — Multi-file batch triage (up to 10 receipts) with cross-batch duplicate check
  GET    /api/history              — Searchable/filterable persistent SQLite scan history
  DELETE /api/history/<run_id>     — Delete one scan entry
  POST   /api/history/clear        — Clear scan history
  GET    /api/history/export.csv   — Export full scan history CSV
  GET    /api/model                — Local AI classifier metrics, confusion matrix & feature importances
  POST   /api/model/retrain        — Retrain the local NumPy ML model on a fresh synthetic corpus
  POST   /api/ask-ai               — Interactive Gemini Q&A on an analyzed receipt (graceful fallback)
  GET    /api/report/<run_id>.json — Download full JSON audit report
  GET    /api/report/<run_id>.csv  — Download flattened CSV audit report
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

import forensics
import history_db
import ml_model
import ocr_checks
import scorer
import synthetic_data

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SAMPLES_DIR = BASE_DIR / "samples"
REPORTS_CACHE: dict[str, dict[str, Any]] = {}

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB total (supports batch upload up to 10 files)
MAX_CACHED_REPORTS = 50
MAX_BATCH_FILES = 10


def _load_dotenv_if_present() -> None:
    """Minimal zero-dependency .env loader so GEMINI_API_KEY works out of the box."""
    env_file = BASE_DIR / ".env"
    if not env_file.is_file():
        return
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def _cleanup_old_artifacts(max_age_seconds: int = 3600) -> None:
    """Prune stale generated heatmaps older than 1 hour to keep disk usage tiny."""
    now = time.time()
    for p in UPLOAD_DIR.glob("*"):
        if p.name == ".gitkeep" or not p.is_file():
            continue
        try:
            if now - p.stat().st_mtime > max_age_seconds:
                p.unlink(missing_ok=True)
        except Exception:
            pass


def _load_sample_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        try:
            synthetic_data.generate_samples(SAMPLES_DIR)
        except Exception:
            return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(data.get("samples", []))
    except Exception:
        return []


def _safe_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = re.sub(r"[^\d.]", "", str(raw).strip())
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def _is_safe_artifact_name(name: str) -> bool:
    return bool(re.match(r"^[a-f0-9]{12}_(original|ela|noise|ghost|copymove|overlay)\.jpg$", name))


def _analyze_single_path(
    *,
    target_path: Path,
    display_filename: str,
    run_id: str,
    is_sample: bool,
    expected_amount: float | None = None,
    manual_fields: dict[str, str] | None = None,
    demo_sidecar: dict[str, Any] | None = None,
    run_gemini: bool = True,
    record_history: bool = True,
) -> dict[str, Any]:
    """Run the full forensic + OCR + replay + local AI + scorer pipeline on one image."""
    t0 = time.perf_counter()
    forensics_res = forensics.run_forensics(
        file_path=target_path,
        output_dir=UPLOAD_DIR,
        run_id=run_id,
        original_filename=display_filename,
    )
    ocr_res = ocr_checks.run_ocr_and_rules(
        image_path=target_path,
        manual_fields=manual_fields,
        demo_sidecar_fields=demo_sidecar,
        expected_amount=expected_amount,
    )
    replay_info = history_db.check_replay(
        sha256=forensics_res["sha256"],
        dhash=forensics_res["dhash"],
        utr=str(ocr_res["fields"].get("utr", "")),
        is_sample=is_sample,
    )
    ml_pred = ml_model.predict_fraud_probability(forensics_res, ocr_res)
    score_res = scorer.compute_risk_score(
        forensics_res=forensics_res,
        ocr_res=ocr_res,
        filename=display_filename,
        expected_amount=expected_amount,
        ml_prediction=ml_pred,
        replay_info=replay_info,
    )

    flagged_rules = [r for r in ocr_res["rules"] if r["status"] in ("fail", "warning")]
    if run_gemini:
        gemini_res = ocr_checks.analyze_crops_with_gemini(
            image_path=UPLOAD_DIR / forensics_res["artifacts"]["original"],
            crop_paths=forensics_res["artifacts"]["crops"],
            forensic_summary=forensics_res,
            ocr_fields=ocr_res["fields"],
            flagged_rules=flagged_rules,
        )
    else:
        gemini_res = {
            "enabled": bool(ocr_checks.get_gemini_api_key()),
            "status": "skipped",
            "summary": "Gemini AI crop explanation skipped.",
        }

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

    artifact_urls = {
        key: f"/artifacts/{forensics_res['artifacts'][key]}"
        for key in ("original", "ela", "noise", "ghost", "copymove", "overlay")
    }

    report: dict[str, Any] = {
        "run_id": run_id,
        "processing_ms": elapsed_ms,
        "is_sample": is_sample,
        **score_res,
        "ml_prediction": ml_pred,
        "replay": replay_info,
        "artifact_urls": artifact_urls,
        "forensics": {
            "sha256": forensics_res["sha256"],
            "dhash": forensics_res["dhash"],
            "analysis_size": forensics_res["analysis_size"],
            "metadata": forensics_res["metadata"],
            "ela": forensics_res["ela"],
            "noise_and_edge": forensics_res["noise_and_edge"],
            "jpeg_ghost": forensics_res["jpeg_ghost"],
            "dct": forensics_res["dct"],
            "copy_move": forensics_res["copy_move"],
            "suspicious_regions": forensics_res["suspicious_regions"],
        },
        "ocr": {
            "ocr_status": ocr_res["ocr_status"],
            "tesseract_message": ocr_res["tesseract_message"],
            "field_source": ocr_res["field_source"],
            "fields": ocr_res["fields"],
            "geometry": ocr_res["geometry"],
            "tesseract_line_anomalies": ocr_res["tesseract_line_anomalies"],
            "rules": ocr_res["rules"],
        },
        "gemini": gemini_res,
        "export_urls": {
            "json": f"/api/report/{run_id}.json",
            "csv": f"/api/report/{run_id}.csv",
        },
    }

    REPORTS_CACHE[run_id] = report
    if len(REPORTS_CACHE) > MAX_CACHED_REPORTS:
        REPORTS_CACHE.pop(next(iter(REPORTS_CACHE)), None)

    if record_history:
        try:
            history_db.record_scan(report)
        except Exception:
            pass

    return report


def create_app() -> Flask:
    _load_dotenv_if_present()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    history_db.init_db()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    @app.errorhandler(413)
    def handle_too_large(_e):
        return jsonify({"error": "Upload too large. Maximum total payload is 25 MB."}), 413

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/healthz")
    def healthz():
        return jsonify({"status": "ok", "app": "FakeReceipt", "version": "2.0-ai"}), 200

    @app.route("/api/status")
    def api_status():
        ocr_status = ocr_checks.get_ocr_status()
        gemini_enabled = bool(ocr_checks.get_gemini_api_key())
        samples = _load_sample_manifest()
        metrics = ml_model.get_model_metrics()
        db_stats = history_db.get_history_stats()
        return jsonify(
            {
                "app": "FakeReceipt",
                "version": "2.0-ai",
                "ocr": ocr_status,
                "gemini": {
                    "enabled": gemini_enabled,
                    "model": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                },
                "ml_model": {
                    "available": bool(metrics.get("available")),
                    "accuracy": metrics.get("cv_metrics", {}).get("accuracy") if metrics.get("available") else None,
                    "f1": metrics.get("cv_metrics", {}).get("f1") if metrics.get("available") else None,
                },
                "history_stats": db_stats,
                "sample_count": len(samples),
                "disclaimer": scorer.DISCLAIMER,
            }
        )

    @app.route("/api/samples")
    def api_samples():
        samples = _load_sample_manifest()
        items = [
            {
                "filename": s["filename"],
                "title": s["title"],
                "category": s["category"],
                "expected_band": s["expected_band"],
                "description": s["description"],
                "preview_url": f"/samples/{s['filename']}",
            }
            for s in samples
        ]
        return jsonify({"samples": items})

    @app.route("/samples/<path:filename>")
    def serve_sample(filename: str):
        safe = secure_filename(filename)
        if not safe or not (SAMPLES_DIR / safe).is_file():
            return jsonify({"error": "Sample not found."}), 404
        return send_from_directory(SAMPLES_DIR, safe)

    @app.route("/artifacts/<path:filename>")
    def serve_artifact(filename: str):
        if not _is_safe_artifact_name(filename):
            return jsonify({"error": "Invalid artifact name."}), 400
        if not (UPLOAD_DIR / filename).is_file():
            return jsonify({"error": "Artifact not found."}), 404
        return send_from_directory(UPLOAD_DIR, filename)

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        _cleanup_old_artifacts()
        run_id = uuid.uuid4().hex[:12]

        sample_name = (request.form.get("sample_name") or "").strip()
        expected_amount = _safe_float(request.form.get("expected_amount"))
        run_gemini = (request.form.get("use_gemini") or "1").strip() not in ("0", "false", "no")

        manual_fields = {
            "amount": (request.form.get("manual_amount") or "").strip(),
            "payee": (request.form.get("manual_payee") or "").strip(),
            "date_time": (request.form.get("manual_date_time") or "").strip(),
            "upi_handle": (request.form.get("manual_upi_handle") or "").strip(),
            "utr": (request.form.get("manual_utr") or "").strip(),
            "status": (request.form.get("manual_status") or "").strip(),
        }
        has_manual = any(manual_fields.values())

        demo_sidecar: dict[str, Any] | None = None
        display_filename = ""
        target_path: Path | None = None
        cleanup_source = False

        if sample_name:
            safe_sample = secure_filename(sample_name)
            candidate = SAMPLES_DIR / safe_sample
            if not candidate.is_file():
                return jsonify({"error": "Selected sample receipt was not found."}), 404
            target_path = candidate
            display_filename = safe_sample
            for s in _load_sample_manifest():
                if s["filename"] == safe_sample:
                    demo_sidecar = s.get("demo_sidecar_fields")
                    break
        else:
            upload = request.files.get("file")
            if upload is None or not upload.filename:
                return jsonify({"error": "Please upload a receipt screenshot or select a sample."}), 400
            display_filename = secure_filename(upload.filename)
            ext = Path(display_filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify(
                    {"error": f"Unsupported file type '{ext}'. Upload JPG, JPEG, PNG, or WEBP."}
                ), 400
            target_path = UPLOAD_DIR / f"{run_id}_input{ext}"
            upload.save(target_path)
            cleanup_source = True

        try:
            report = _analyze_single_path(
                target_path=target_path,
                display_filename=display_filename,
                run_id=run_id,
                is_sample=bool(sample_name),
                expected_amount=expected_amount,
                manual_fields=manual_fields if has_manual else None,
                demo_sidecar=demo_sidecar,
                run_gemini=run_gemini,
                record_history=True,
            )
            return jsonify(report)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Analysis failed: {type(exc).__name__}: {exc}"}), 500
        finally:
            if cleanup_source and target_path is not None and target_path.exists():
                target_path.unlink(missing_ok=True)

    @app.route("/api/batch", methods=["POST"])
    def api_batch():
        """Analyze up to 10 uploaded receipts (or all built-in samples) and rank by risk."""
        _cleanup_old_artifacts()
        use_samples = (request.form.get("use_samples") or "0").strip() == "1"
        results: list[dict[str, Any]] = []
        seen_hashes: dict[str, str] = {}
        seen_dhashes: list[tuple[str, str]] = []

        if use_samples:
            samples = _load_sample_manifest()[:MAX_BATCH_FILES]
            for s in samples:
                run_id = uuid.uuid4().hex[:12]
                p = SAMPLES_DIR / s["filename"]
                if not p.is_file():
                    continue
                rep = _analyze_single_path(
                    target_path=p,
                    display_filename=s["filename"],
                    run_id=run_id,
                    is_sample=True,
                    demo_sidecar=s.get("demo_sidecar_fields"),
                    run_gemini=False,
                    record_history=False,
                )
                results.append(rep)
        else:
            files = request.files.getlist("files")
            if not files:
                return jsonify({"error": "Upload at least one image for batch scanning."}), 400
            for upload in files[:MAX_BATCH_FILES]:
                if not upload or not upload.filename:
                    continue
                fname = secure_filename(upload.filename)
                ext = Path(fname).suffix.lower()
                if ext not in ALLOWED_EXTENSIONS:
                    continue
                run_id = uuid.uuid4().hex[:12]
                tpath = UPLOAD_DIR / f"{run_id}_batch{ext}"
                upload.save(tpath)
                try:
                    rep = _analyze_single_path(
                        target_path=tpath,
                        display_filename=fname,
                        run_id=run_id,
                        is_sample=False,
                        run_gemini=False,
                        record_history=True,
                    )
                    # Cross-batch duplicate detection
                    sha = rep["forensics"]["sha256"]
                    dh = rep["forensics"]["dhash"]
                    dup_note = ""
                    if sha in seen_hashes:
                        dup_note = f"Exact copy of '{seen_hashes[sha]}' in this batch"
                    else:
                        for prev_dh, prev_name in seen_dhashes:
                            if history_db.hamming_distance_hex(dh, prev_dh) <= 6:
                                dup_note = f"Near-duplicate of '{prev_name}' in this batch"
                                break
                    seen_hashes[sha] = fname
                    seen_dhashes.append((dh, fname))
                    rep["batch_duplicate_note"] = dup_note
                    results.append(rep)
                finally:
                    tpath.unlink(missing_ok=True)

        results.sort(key=lambda r: r["risk_score"], reverse=True)
        summary_rows = [
            {
                "run_id": r["run_id"],
                "filename": r["filename"],
                "risk_score": r["risk_score"],
                "risk_band": r["risk_band"],
                "heuristic_score": r["heuristic_score"],
                "ml_probability": r["ml_prediction"].get("probability"),
                "amount": r["ocr"]["fields"].get("amount", ""),
                "utr": r["ocr"]["fields"].get("utr", ""),
                "processing_ms": r["processing_ms"],
                "thumbnail": r["artifact_urls"]["original"],
                "overlay": r["artifact_urls"]["overlay"],
                "batch_duplicate_note": r.get("batch_duplicate_note", ""),
                "replay_alert": r["replay"].get("is_alert", False),
                "export_json": r["export_urls"]["json"],
                "export_csv": r["export_urls"]["csv"],
            }
            for r in results
        ]
        return jsonify({"count": len(summary_rows), "results": summary_rows})

    @app.route("/api/history")
    def api_history():
        band = (request.args.get("band") or "").strip()
        search = (request.args.get("q") or "").strip()
        scans = history_db.list_scans(limit=80, band=band, search=search)
        stats = history_db.get_history_stats()
        return jsonify({"stats": stats, "scans": scans})

    @app.route("/api/history/<run_id>", methods=["DELETE"])
    def api_history_delete(run_id: str):
        ok = history_db.delete_scan(run_id)
        return jsonify({"deleted": ok}), (200 if ok else 404)

    @app.route("/api/history/clear", methods=["POST"])
    def api_history_clear():
        count = history_db.clear_history()
        return jsonify({"cleared": count})

    @app.route("/api/history/export.csv")
    def api_history_export():
        csv_data = history_db.export_history_csv()
        return Response(
            csv_data,
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="fakereceipt_history.csv"'},
        )

    @app.route("/api/model")
    def api_model():
        return jsonify(ml_model.get_model_metrics())

    @app.route("/api/model/retrain", methods=["POST"])
    def api_model_retrain():
        try:
            metrics = ml_model.train_model(corpus_size=80, k_folds=5)
            ml_model.load_model(force_reload=True)
            metrics["available"] = True
            return jsonify(metrics)
        except Exception as exc:
            return jsonify({"error": f"Retrain failed: {type(exc).__name__}: {exc}"}), 500

    @app.route("/api/ask-ai", methods=["POST"])
    def api_ask_ai():
        body = request.get_json(silent=True) or {}
        run_id = str(body.get("run_id") or "").strip()
        question = str(body.get("question") or "").strip()
        report = REPORTS_CACHE.get(run_id)
        if not report:
            return jsonify({"error": "Receipt report expired or not found. Analyze again first."}), 404
        orig_name = Path(report["artifact_urls"]["original"]).name
        res = ocr_checks.ask_gemini_followup(
            image_path=UPLOAD_DIR / orig_name,
            forensic_summary=report["forensics"],
            ocr_fields=report["ocr"]["fields"],
            question=question,
        )
        return jsonify(res)

    @app.route("/api/report/<run_id>.json")
    def export_json(run_id: str):
        report = REPORTS_CACHE.get(run_id)
        if not report:
            return jsonify({"error": "Report expired or not found. Re-run analysis first."}), 404
        return Response(
            json.dumps(report, indent=2),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="fakereceipt_{run_id}.json"'},
        )

    @app.route("/api/report/<run_id>.csv")
    def export_csv(run_id: str):
        report = REPORTS_CACHE.get(run_id)
        if not report:
            return jsonify({"error": "Report expired or not found. Re-run analysis first."}), 404
        return Response(
            scorer.report_to_csv(report),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="fakereceipt_{run_id}.csv"'},
        )

    return app


app = create_app()

if __name__ == "__main__":
    if not (SAMPLES_DIR / "manifest.json").is_file():
        synthetic_data.generate_samples(SAMPLES_DIR)
    if not ml_model.MODEL_PATH.is_file():
        print("First run: training local AI model...")
        ml_model.train_model(corpus_size=80, k_folds=5)
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG", "0").strip() == "1"
    print(f"FakeReceipt v2 AI running at http://{host}:{port}  (OCR: {ocr_checks.get_ocr_status()['engine_label']})")
    app.run(host=host, port=port, debug=debug)
