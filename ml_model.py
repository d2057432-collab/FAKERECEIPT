"""
ml_model.py — Pure-NumPy Explainable Local AI Classifier for FakeReceipt.

Why pure NumPy?
  - Zero extra heavy dependencies (no PyTorch / TensorFlow / GPU / pickle risks)
  - Trains on real extracted forensic + OCR features in ~20 seconds on CPU
  - Infers in <1 ms per receipt completely offline
  - Exact additive feature contributions (log-odds SHAP-like attribution: w_i * z_i)
  - Transparent 5-fold stratified cross-validation metrics saved in `models/metrics.json`

Explicit design invariant:
  - Missing EXIF metadata is NEVER included as a fraud feature, guaranteeing chat-app
    stripped receipts (WhatsApp/Telegram) are treated neutrally by the AI model.

Train directly from CLI:
    python ml_model.py
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import forensics
import ocr_checks
import synthetic_data

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "receipt_ai.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Fixed schema of 15 interpretable forensic & rule features
FEATURE_NAMES = [
    "ela_anomaly_score",
    "ela_interior_p98",
    "ela_high_median_blocks",
    "noise_anomaly_score",
    "noise_interior_p98",
    "edge_anomaly_score",
    "jpeg_ghost_score",
    "dct_periodicity_score",
    "copy_move_score",
    "editor_marker_flag",
    "aspect_unusual_flag",
    "geometry_anomaly_score",
    "rule_amount_conflict",
    "rule_bad_timestamp",
    "rule_bad_utr_or_vpa",
]

FEATURE_LABELS = {
    "ela_anomaly_score": "ELA Anomaly Score",
    "ela_interior_p98": "Interior ELA (98th %ile)",
    "ela_high_median_blocks": "High-Error Block Cluster",
    "noise_anomaly_score": "Noise Variance Score",
    "noise_interior_p98": "Interior Noise Residual",
    "edge_anomaly_score": "Edge Sharpness Variance",
    "jpeg_ghost_score": "JPEG Ghost Score",
    "dct_periodicity_score": "8×8 DCT Double-JPEG Score",
    "copy_move_score": "Copy-Move Clone Score",
    "editor_marker_flag": "Editor Software Metadata",
    "aspect_unusual_flag": "Unusual Aspect / Size",
    "geometry_anomaly_score": "Font / Baseline Anomaly",
    "rule_amount_conflict": "Amount Conflict Rule",
    "rule_bad_timestamp": "Impossible Timestamp Rule",
    "rule_bad_utr_or_vpa": "Invalid UTR / UPI Handle",
}


def extract_feature_vector(forensics_res: dict[str, Any], ocr_res: dict[str, Any]) -> np.ndarray:
    """Extract a standardized-ready numeric vector from forensics + OCR outputs."""
    ela = forensics_res.get("ela", {})
    ne = forensics_res.get("noise_and_edge", {})
    ghost = forensics_res.get("jpeg_ghost", {})
    dct = forensics_res.get("dct", {})
    cm = forensics_res.get("copy_move", {})
    meta = forensics_res.get("metadata", {})
    geo = ocr_res.get("geometry", {})
    rules = {r["id"]: r for r in ocr_res.get("rules", [])}

    editor_flag = 1.0 if meta.get("editor_hits") else 0.0
    aspect_flag = 1.0 if meta.get("aspect_flag", "normal") != "normal" else 0.0
    amount_fail = 1.0 if rules.get("amount_consistency", {}).get("status") == "fail" else 0.0
    ts_fail = 1.0 if rules.get("timestamp_validity", {}).get("status") == "fail" else 0.0
    utr_vpa_fail = (
        1.0
        if (
            rules.get("utr_format", {}).get("status") == "fail"
            or rules.get("upi_handle", {}).get("status") == "fail"
        )
        else 0.0
    )

    vals = [
        float(ela.get("anomaly_score", 0.0)) / 100.0,
        min(float(ela.get("interior_ela_p98", 0.0)) / 3.0, 2.0),
        min(float(ela.get("high_median_blocks", 0.0)) / 15.0, 2.0),
        float(ne.get("noise_anomaly_score", 0.0)) / 100.0,
        min(float(ne.get("interior_noise_p98", 0.0)) / 3.0, 2.0),
        float(ne.get("edge_anomaly_score", 0.0)) / 100.0,
        float(ghost.get("anomaly_score", 0.0)) / 100.0,
        float(dct.get("periodicity_score", 0.0)) / 100.0,
        float(cm.get("anomaly_score", 0.0)) / 100.0,
        editor_flag,
        aspect_flag,
        float(geo.get("anomaly_score", 0.0)) / 100.0,
        amount_fail,
        ts_fail,
        utr_vpa_fail,
    ]
    return np.array(vals, dtype=np.float64)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.6,
    lr: float = 0.35,
    epochs: int = 900,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Train an L2-regularized Logistic Regression classifier with standardization."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    # Guard constant features cleanly so zero-variance features contribute 0
    safe_std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / safe_std

    n, d = Xs.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    # Balance class weights mildly
    pos = max(1.0, float(np.sum(y == 1)))
    neg = max(1.0, float(np.sum(y == 0)))
    sample_w = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))

    for _ in range(epochs):
        logits = Xs @ w + b
        probs = _sigmoid(logits)
        err = (probs - y) * sample_w
        grad_w = (Xs.T @ err) / n + (l2 / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, float(b), mean, safe_std


def _compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without external libraries."""
    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5
    wins = 0.0
    for ps in pos_scores:
        wins += float(np.sum(ps > neg_scores)) + 0.5 * float(np.sum(ps == neg_scores))
    return wins / (len(pos_scores) * len(neg_scores))


def _stratified_folds(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_splits = np.array_split(pos_idx, k)
    neg_splits = np.array_split(neg_idx, k)
    folds = []
    for i in range(k):
        val = np.concatenate([pos_splits[i], neg_splits[i]])
        train = np.setdiff1d(np.arange(len(y)), val, assume_unique=False)
        folds.append((train, val))
    return folds


def _classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    auc = _compute_roc_auc(y_true, probs)
    return {
        "accuracy": round(acc * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def train_model(corpus_size: int = 80, k_folds: int = 5) -> dict[str, Any]:
    """
    Generate a balanced synthetic receipt corpus in a temp dir, extract real
    forensic + rule features, run stratified K-fold CV, fit final model, and
    save weights + evaluation metrics safely to `models/`.
    """
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fakereceipt_ml_"))

    try:
        records = synthetic_data.generate_training_corpus(tmp_dir, total_count=corpus_size, seed=2026)
        X_rows = []
        y_rows = []

        for idx, rec in enumerate(records):
            f_res = forensics.run_forensics(
                rec["path"],
                tmp_dir,
                run_id=f"tr{idx:04d}",
                skip_images=True,
            )
            geo = ocr_checks.detect_text_geometry_anomalies(rec["path"])
            rules = ocr_checks.evaluate_rule_checks(rec["fields"], geo, expected_amount=None)
            o_res = {"geometry": geo, "rules": rules, "fields": rec["fields"]}
            X_rows.append(extract_feature_vector(f_res, o_res))
            y_rows.append(int(rec["label"]))

        X = np.vstack(X_rows)
        y = np.array(y_rows, dtype=np.int32)

        # Stratified K-fold Cross-Validation
        oof_probs = np.zeros(len(y), dtype=np.float64)
        folds = _stratified_folds(y, k=k_folds, seed=42)
        for train_idx, val_idx in folds:
            w, b, mean, std = _fit_logreg(X[train_idx], y[train_idx])
            Xv = (X[val_idx] - mean) / std
            oof_probs[val_idx] = _sigmoid(Xv @ w + b)

        cv_metrics = _classification_metrics(y, oof_probs, threshold=0.5)

        # Fit final model on full balanced corpus
        w_final, b_final, mean_final, std_final = _fit_logreg(X, y)

        # Compute normalized global feature importances (|w_i| / sum(|w|))
        abs_w = np.abs(w_final)
        w_sum = float(np.sum(abs_w)) or 1.0
        importances = [
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "weight": round(float(w_final[i]), 4),
                "importance_pct": round(float((abs_w[i] / w_sum) * 100.0), 1),
            }
            for i, name in enumerate(FEATURE_NAMES)
        ]
        importances.sort(key=lambda item: item["importance_pct"], reverse=True)

        trained_at = datetime.now(timezone.utc).isoformat()
        elapsed_s = round(time.perf_counter() - t0, 2)

        model_payload = {
            "version": "1.0-logreg-numpy",
            "algorithm": "L2-Regularized Logistic Regression (Pure NumPy)",
            "trained_at": trained_at,
            "training_samples": int(len(y)),
            "genuine_count": int(np.sum(y == 0)),
            "tampered_count": int(np.sum(y == 1)),
            "feature_names": FEATURE_NAMES,
            "weights": [round(float(v), 6) for v in w_final],
            "bias": round(float(b_final), 6),
            "mean": [round(float(v), 6) for v in mean_final],
            "std": [round(float(v), 6) for v in std_final],
            "exif_excluded_note": "EXIF absence is intentionally excluded from model features (neutral policy).",
        }

        metrics_payload = {
            "version": model_payload["version"],
            "algorithm": model_payload["algorithm"],
            "trained_at": trained_at,
            "training_time_sec": elapsed_s,
            "samples": int(len(y)),
            "genuine_count": int(np.sum(y == 0)),
            "tampered_count": int(np.sum(y == 1)),
            "k_folds": k_folds,
            "cv_metrics": cv_metrics,
            "feature_importances": importances,
            "note": (
                "Evaluated via stratified 5-fold cross-validation on a synthetic offline corpus "
                "covering genuine receipts (single-save & WhatsApp recompression) and 5 tamper modes "
                "(spliced patches, shifted digits, editor metadata/bad rules, copy-move clones, double-JPEG)."
            ),
        }

        MODEL_PATH.write_text(json.dumps(model_payload, indent=2), encoding="utf-8")
        METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        return metrics_payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_CACHE: dict[str, Any] = {}


def load_model(force_reload: bool = False) -> dict[str, Any] | None:
    if not force_reload and "model" in _CACHE:
        return _CACHE["model"]
    if not MODEL_PATH.is_file():
        return None
    try:
        data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        _CACHE["model"] = data
        return data
    except Exception:
        return None


def get_model_metrics() -> dict[str, Any]:
    if not METRICS_PATH.is_file():
        return {"available": False, "message": "Model not trained yet. Run `python ml_model.py` or click Retrain."}
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    except Exception as exc:
        return {"available": False, "message": f"Failed to read metrics: {exc}"}


def predict_fraud_probability(
    forensics_res: dict[str, Any],
    ocr_res: dict[str, Any],
) -> dict[str, Any]:
    """
    Predict calibrated fraud probability (0–100%) using the local NumPy ML model
    and compute exact additive log-odds feature contributions for Explainable AI.
    """
    model = load_model()
    if model is None:
        return {
            "available": False,
            "probability": None,
            "label": "Unavailable",
            "contributions": [],
            "note": "Local ML model not trained yet. Using heuristic forensic + rule score only.",
        }

    x = extract_feature_vector(forensics_res, ocr_res)
    w = np.array(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)

    z = (x - mean) / std
    contrib = w * z
    logit = float(np.sum(contrib) + b)
    prob = float(_sigmoid(np.array([logit]))[0]) * 100.0

    # Build top positive/negative feature attributions for UI bars
    details = []
    for i, name in enumerate(FEATURE_NAMES):
        details.append(
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "raw_value": round(float(x[i]), 3),
                "impact": round(float(contrib[i]), 3),
                "direction": "risk" if contrib[i] > 0.02 else ("safe" if contrib[i] < -0.02 else "neutral"),
            }
        )
    details.sort(key=lambda d: abs(d["impact"]), reverse=True)

    return {
        "available": True,
        "version": model.get("version", "1.0"),
        "algorithm": model.get("algorithm", "Logistic Regression"),
        "probability": round(prob, 1),
        "label": "Likely Tampered" if prob >= 60 else ("Uncertain" if prob >= 35 else "Likely Genuine"),
        "logit": round(logit, 3),
        "contributions": details[:8],
        "note": "Local offline AI probability (missing EXIF excluded from feature vector).",
    }


if __name__ == "__main__":
    print("Training FakeReceipt local AI classifier (pure NumPy, CPU-only)...")
    metrics = train_model(corpus_size=80, k_folds=5)
    cv = metrics["cv_metrics"]
    print(f"Done in {metrics['training_time_sec']}s! Saved to {MODEL_PATH}")
    print(
        f"5-Fold CV -> Accuracy: {cv['accuracy']}% | Precision: {cv['precision']}% | "
        f"Recall: {cv['recall']}% | F1: {cv['f1']}% | ROC-AUC: {cv['roc_auc']}"
    )
    print("Confusion Matrix:", cv["confusion_matrix"])
    print("Top 5 Features:")
    for item in metrics["feature_importances"][:5]:
        print(f"  - {item['label']:28s}: {item['importance_pct']:4.1f}% (w={item['weight']:+.3f})")
