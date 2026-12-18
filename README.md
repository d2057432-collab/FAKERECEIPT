# FakeReceipt AI v2 — UPI Screenshot & Payment Receipt Fraud Detector

An offline-first, CPU-friendly AI & image-forensics web app built with **Python 3, Flask, Pillow, OpenCV, NumPy, and SQLite** for college major projects and viva demonstrations.

> **Disclaimer:** FakeReceipt outputs an explainable **decision-support risk score (0–100)** combining image forensics, OCR/rule checks, replay detection, and a local ML classifier. It is **NOT legal proof** or bank verification. Always confirm received funds directly inside your official bank statement or UPI app.

---

## What's New in AI v2

- **Local Explainable AI Classifier (`ml_model.py`)** — Pure-NumPy L2-regularized Logistic Regression trained offline on 15 real forensic + rule features (zero GPU, zero PyTorch/pickle bloat). Reports 5-fold stratified CV Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, and exact additive log-odds feature contributions (`w_i * z_i`). **EXIF absence is explicitly excluded from AI fraud features.**
- **Hybrid Ensemble Risk Scoring (`scorer.py`)** — Transparent fusion: `0.65 × Heuristic Score + 0.35 × Local AI Probability` (plus replay/expected-amount guardrails).
- **3 New Digital Forensics Algorithms (`forensics.py`)**:
  - **JPEG Ghost Analysis** (multi-quality Q60–Q94 scan for differently compressed patches)
  - **ORB Copy-Move Clone Detection** (spatial translation-vector clustering catching rigid cloned patches/digits)
  - **8×8 DCT Periodicity Check** (double-JPEG frequency-domain quantization artifact score)
- **Persistent SQLite Scan History & Replay Guard (`history_db.py`)** — Tracks SHA-256, 64-bit perceptual **dHash**, and UTRs to catch **replayed/duplicate screenshots** (exact reuse, re-compressed forwards, or duplicate UTR claims).
- **Batch Receipt Triage (`/api/batch`)** — Scan up to 10 receipts at once (or all 8 demo samples), ranked High → Low with cross-batch duplicate detection.
- **5-Layer Interactive Viewer + Zoom Lightbox** — `ELA` | `Noise` | `JPEG Ghost` | `Copy-Move` | `Tamper Boxes`, `Side-by-Side` & `Slider` modes, and click-to-zoom full-screen inspection.
- **AI Model Lab Tab** — Live CV metrics, confusion matrix, learned feature importances, and 1-click **Retrain Model Live** button.
- **Interactive Gemini Q&A Hook (`/api/ask-ai`)** — Preset question chips + custom prompt box (gracefully disabled offline when `GEMINI_API_KEY` is unset).
- **Print / Save PDF Audit Report** — One-click print-optimized `@media print` layout for hard-copy viva submissions.

---

## Quick Setup & Run (Windows 11 PowerShell)

```powershell
cd C:\Users\hHP\.gemini\antigravity\scratch\FakeReceipt

# Optional fresh virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate 8 offline demo receipts (already generated!)
python synthetic_data.py

# Train the local pure-NumPy AI classifier (already trained!)
python ml_model.py

# Start the web app
python app.py
```

Open **http://127.0.0.1:5000**.

---

## 8 Built-in Offline Demo Samples

| Sample | Scenario | Expected |
| :--- | :--- | :--- |
| `01_genuine_upi_receipt.jpg` | Clean single-save receipt | **Low** |
| `02_genuine_whatsapp_stripped.jpg` | Uniform WhatsApp recompression, zero EXIF (`NEUTRAL`) | **Low** |
| `03_tampered_edited_amount.jpg` | Spliced sharp `₹5,000.00` patches on low-Q base | **High** |
| `04_tampered_shifted_text.jpg` | Oversized shifted `5`, darker ink, `₹500` vs `₹5,000` conflict | **High** |
| `05_tampered_metadata_rules.png` | Photoshop PNG tag, `2028-02-30 25:61`, dummy UTR `123456789012`, bad VPA | **High** |
| `06_tampered_double_jpeg_splice.jpg` | Double-JPEG receipt with pasted payee & UTR boxes | **High** |
| `07_tampered_copy_move_clone.jpg` | Rigidly cloned `₹1,500.00` region detected by ORB Copy-Move | **High** |
| `08_genuine_darkmode_upi.jpg` | Clean dark-mode UPI receipt | **Low** |

---

## 2-Minute Viva Demo Script

1. **[0:00–0:20] Intro:** Introduce **FakeReceipt AI v2** — a CPU-only hybrid fraud detector fusing 5 visual forensic layers, OCR/geometry rules, replay protection, and a pure-NumPy explainable ML classifier (decision-support, not legal proof).
2. **[0:20–0:45] Genuine & Dark-Mode + WhatsApp Neutrality:** Click **Genuine (WhatsApp Recompressed)** and **Genuine (Dark Mode)**. Both score **Low Risk**; show **EXIF = NEUTRAL (+0 pts)** and the Local AI diverging bars staying green.
3. **[0:45–1:15] Edited Patch + Copy-Move Clone:** Click **Tampered: Edited Amount Patch** → toggle **Tamper Boxes** & **Slider** (both edited `₹5,000` patches boxed). Then click **Tampered: Copy-Move Clone** → open the **Copy-Move** tab showing parallel red lines connecting the cloned `₹1,500.00` region!
4. **[1:15–1:40] Batch Scan, Replay Guard & Print PDF:** Switch to **Batch Scan** → click **Scan All 8 Demo Samples** to show instant triage ranking. Mention that re-uploading the same file triggers **SQLite Replay Detection** via SHA-256 / dHash / UTR. Click **Print / PDF** to show the clean audit report.
5. **[1:40–2:00] AI Model Lab:** Open **AI Model Lab** to show real 5-fold CV **Accuracy / Precision / Recall / F1 / ROC-AUC**, Confusion Matrix, learned feature importances, and the **Retrain Model Live** button. Mention optional **Tesseract OCR** and **Gemini Q&A** hooks.
