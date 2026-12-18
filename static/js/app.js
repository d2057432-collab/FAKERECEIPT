/* FakeReceipt AI v2 — Lightweight Zero-CDN Controller */

(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    selectedFile: null,
    selectedSample: null,
    currentReport: null,
    activeMap: "ela",
    activeView: "side",
    activeFilter: "all",
  };

  const MAP_META = {
    ela: {
      caption: "ELA Heatmap (JPEG Q90 Residual)",
      desc: "Highlights localized JPEG re-compression spikes. Uniform receipts stay cool; spliced patches glow hot.",
      short: "ELA Map",
    },
    noise: {
      caption: "Local Noise Variance Map (Laplacian High-Pass)",
      desc: "Reveals high-frequency noise mismatches between pasted patches and surrounding background.",
      short: "Noise Map",
    },
    ghost: {
      caption: "JPEG Ghost Map (Multi-Quality Q60–Q94 Scan)",
      desc: "Spots regions whose compression history differs from the rest of the receipt.",
      short: "JPEG Ghost",
    },
    copymove: {
      caption: "ORB Copy-Move Clone Detection",
      desc: "Draws lines connecting rigid duplicated keypoint clusters copied from one area of the receipt to another.",
      short: "Copy-Move",
    },
    overlay: {
      caption: "Tamper Overlay & Suspicious Regions",
      desc: "Combines localized ELA & noise Z-scores with bounding boxes around top anomalous patches.",
      short: "Tamper Overlay",
    },
  };

  function riskColor(score) {
    if (score < 35) return "var(--low)";
    if (score < 65) return "var(--medium)";
    return "var(--high)";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(msg, targetId = "errorBox") {
    const box = $(targetId);
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function clearError(targetId = "errorBox") {
    const box = $(targetId);
    box.textContent = "";
    box.classList.add("hidden");
  }

  function setLoading(busy) {
    const btn = $("analyzeBtn");
    btn.disabled = busy;
    btn.querySelector(".btn-label").textContent = busy ? "Analyzing…" : "Analyze with Forensics + AI";
    $("btnSpinner").classList.toggle("hidden", !busy);
    $("progressWrap").classList.toggle("hidden", !busy);
  }

  // ── Tab Navigation ──
  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== `tab-${tabName}`));
    if (tabName === "history") loadHistory();
    if (tabName === "model") loadModelLab();
  }

  // ── Status & Samples ──
  async function loadStatus() {
    try {
      const data = await (await fetch("/api/status")).json();
      const ocrPill = $("ocrPill");
      if (data.ocr?.tesseract_available) {
        ocrPill.textContent = "OCR: Tesseract";
        ocrPill.className = "pill pill-pass";
      } else {
        ocrPill.textContent = "OCR: OpenCV Fallback";
        ocrPill.className = "pill pill-info";
      }

      const mlPill = $("mlPill");
      if (data.ml_model?.available) {
        mlPill.textContent = `AI Model: ${data.ml_model.accuracy}% CV`;
        mlPill.className = "pill pill-pass";
      } else {
        mlPill.textContent = "AI Model: Untrained";
        mlPill.className = "pill pill-warn";
      }

      const gemPill = $("geminiPill");
      if (data.gemini?.enabled) {
        gemPill.textContent = "Gemini: Active";
        gemPill.className = "pill pill-pass";
      } else {
        gemPill.textContent = "Gemini: Off (Local)";
        gemPill.className = "pill pill-muted";
      }
    } catch {
      $("ocrPill").textContent = "Offline";
    }
  }

  async function loadSamples() {
    const wrap = $("samplePills");
    try {
      const data = await (await fetch("/api/samples")).json();
      const samples = data.samples || [];
      if (!samples.length) {
        wrap.innerHTML = '<span class="drop-hint">Run <code>python synthetic_data.py</code> to generate samples.</span>';
        return;
      }
      wrap.innerHTML = "";
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-pill";
        btn.title = s.description;
        btn.dataset.sample = s.filename;
        btn.innerHTML = `<span class="sample-dot ${escapeHtml(s.category)}"></span>${escapeHtml(s.title)}`;
        btn.addEventListener("click", () => {
          clearError();
          state.selectedFile = null;
          state.selectedSample = s.filename;
          $("fileInput").value = "";
          document.querySelectorAll(".sample-pill").forEach((el) => el.classList.toggle("active", el === btn));
          setSelectedPreview(s.preview_url, s.title, `Synthetic demo (${s.expected_band} expected)`);
          runAnalysis();
        });
        wrap.appendChild(btn);
      });
    } catch {
      wrap.innerHTML = '<span class="drop-hint">Could not load sample gallery.</span>';
    }
  }

  function setSelectedPreview(src, name, detail) {
    $("previewThumb").src = src;
    $("selectedName").textContent = name;
    $("selectedDetail").textContent = detail;
    $("dropzoneIdle").classList.add("hidden");
    $("dropzoneSelected").classList.remove("hidden");
  }

  function clearSelection() {
    state.selectedFile = null;
    state.selectedSample = null;
    $("fileInput").value = "";
    $("dropzoneIdle").classList.remove("hidden");
    $("dropzoneSelected").classList.add("hidden");
    document.querySelectorAll(".sample-pill").forEach((el) => el.classList.remove("active"));
  }

  function handleChosenFile(file) {
    clearError();
    if (!file) return;
    if (!/\.(jpe?g|png|webp)$/i.test(file.name)) {
      showError("Unsupported file type. Upload JPG, JPEG, PNG, or WEBP.");
      return;
    }
    state.selectedFile = file;
    state.selectedSample = null;
    document.querySelectorAll(".sample-pill").forEach((el) => el.classList.remove("active"));
    const reader = new FileReader();
    reader.onload = (e) => setSelectedPreview(e.target.result, file.name, `${Math.max(1, Math.round(file.size / 1024))} KB • Ready`);
    reader.readAsDataURL(file);
  }

  // ── Single Analysis ──
  async function runAnalysis() {
    clearError();
    if (!state.selectedFile && !state.selectedSample) {
      showError("Please upload a receipt screenshot or click a quick demo sample.");
      return;
    }
    const fd = new FormData();
    if (state.selectedSample) fd.append("sample_name", state.selectedSample);
    else fd.append("file", state.selectedFile);

    const expected = $("expectedAmount").value.trim();
    if (expected) fd.append("expected_amount", expected);

    const form = $("analyzeForm");
    ["manual_amount", "manual_utr", "manual_upi_handle", "manual_date_time", "manual_payee", "manual_status"].forEach((k) => {
      const el = form.querySelector(`[name="${k}"]`);
      if (el && el.value.trim()) fd.append(k, el.value.trim());
    });

    setLoading(true);
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server error (${res.status})`);
      state.currentReport = data;
      renderReport(data);
      $("askAiAnswer").classList.add("hidden");
      $("resultsSection").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(err.message || "Analysis failed.");
    } finally {
      setLoading(false);
    }
  }

  function renderReport(report) {
    $("resultsSection").classList.remove("hidden");
    $("printMetaLine").textContent = `File: ${report.filename} | SHA-256: ${report.forensics.sha256.slice(0, 16)}… | Generated: ${report.generated_at}`;

    // Replay Alert Banner
    const replay = report.replay || {};
    const rb = $("replayBanner");
    if (replay.is_alert) {
      rb.classList.remove("hidden");
      $("replayBannerText").textContent = replay.note;
    } else {
      rb.classList.add("hidden");
    }

    // Gauge
    const score = Number(report.risk_score || 0);
    const arcLen = 270.18;
    const color = riskColor(score);
    const arc = $("gaugeArc");
    arc.style.stroke = color;
    arc.style.strokeDashoffset = String(arcLen * (1 - Math.max(0, Math.min(100, score)) / 100));

    $("gaugeScore").textContent = String(score);
    $("gaugeScore").style.color = color;
    $("gaugeBand").textContent = `${report.risk_band} Risk`;
    $("gaugeBand").style.color = color;
    $("fusionFormula").textContent = report.fusion_formula || "";
    $("summaryText").textContent = report.summary || "";
    $("metaBadge").textContent = `${report.processing_ms} ms • ${report.forensics.analysis_size.width}×${report.forensics.analysis_size.height}`;
    $("hashBadge").textContent = `SHA-256: ${(report.forensics.sha256 || "").slice(0, 12)}…`;

    $("exportJsonBtn").href = report.export_urls.json;
    $("exportCsvBtn").href = report.export_urls.csv;

    // Sub-scores
    const ss = report.sub_scores || {};
    const setBar = (b, v, val) => {
      const n = Math.max(0, Math.min(100, Number(val || 0)));
      $(v).textContent = `${n}%`;
      $(b).style.width = `${n}%`;
      $(b).style.background = riskColor(n);
    };
    setBar("subForensicsBar", "subForensicsVal", ss.image_forensics);
    setBar("subMlBar", "subMlVal", ss.ml_probability);
    setBar("subMetaBar", "subMetaVal", ss.metadata_header);
    setBar("subGeoBar", "subGeoVal", ss.text_geometry);
    setBar("subOcrBar", "subOcrVal", ss.ocr_rules);

    const ela = report.forensics.ela;
    const ghost = report.forensics.jpeg_ghost || {};
    const cm = report.forensics.copy_move || {};
    const dct = report.forensics.dct || {};
    const meta = report.forensics.metadata;
    $("keyMetrics").innerHTML = `
      <div class="metric-chip"><span>ELA Interior p98</span><strong>${escapeHtml(ela.interior_ela_p98)}</strong></div>
      <div class="metric-chip"><span>JPEG Ghost Ratio</span><strong>${escapeHtml(ghost.ghost_ratio)}×</strong></div>
      <div class="metric-chip"><span>Copy-Move Clones</span><strong>${escapeHtml(cm.cluster_count)} (${escapeHtml(cm.clone_matches)})</strong></div>
      <div class="metric-chip"><span>DCT Comb Score</span><strong>${escapeHtml(dct.periodicity_score)}</strong></div>
      <div class="metric-chip"><span>EXIF Status</span><strong>${escapeHtml(meta.exif_status.toUpperCase())}</strong></div>
      <div class="metric-chip"><span>dHash</span><strong>${escapeHtml((report.forensics.dhash || "").slice(0, 8))}</strong></div>
    `;

    // Visual viewer
    updateViewerImages();

    const regions = report.forensics.suspicious_regions || [];
    const rWrap = $("regionsList");
    if (regions.length) {
      rWrap.classList.remove("hidden");
      rWrap.innerHTML = regions.map((r, i) => `<span class="region-chip"><strong>R${i + 1} (${r.score}%)</strong> — ${escapeHtml(r.reason)}</span>`).join("");
    } else {
      rWrap.classList.add("hidden");
    }

    // Explainable Local AI contributions
    const ml = report.ml_prediction || {};
    const mlPill = $("mlLabelPill");
    if (ml.available) {
      mlPill.textContent = `${ml.probability}% (${ml.label})`;
      mlPill.className = `pill ${ml.probability >= 60 ? "pill-fail" : ml.probability >= 35 ? "pill-warn" : "pill-pass"}`;
      const contribs = ml.contributions || [];
      const maxAbs = Math.max(0.5, ...contribs.map((c) => Math.abs(c.impact)));
      $("xaiList").innerHTML = contribs
        .map((c) => {
          const pct = Math.min(50, (Math.abs(c.impact) / maxAbs) * 48);
          const dir = c.impact >= 0 ? "risk" : "safe";
          const sign = c.impact >= 0 ? "+" : "";
          return `
            <div class="xai-row">
              <span class="xai-name" title="${escapeHtml(c.label)}">${escapeHtml(c.label)}</span>
              <div class="xai-track">
                <div class="xai-center"></div>
                <div class="xai-bar ${dir}" style="width:${pct.toFixed(1)}%"></div>
              </div>
              <span class="xai-val" style="color:${c.impact >= 0 ? "#fca5a5" : "#86efac"}">${sign}${c.impact.toFixed(2)}</span>
            </div>
          `;
        })
        .join("");
    } else {
      mlPill.textContent = "Not Trained";
      mlPill.className = "pill pill-muted";
      $("xaiList").innerHTML = '<p class="drop-hint">Open the <strong>AI Model Lab</strong> tab to train the local NumPy classifier.</p>';
    }

    // Extracted Fields
    const ocr = report.ocr || {};
    const fields = ocr.fields || {};
    const srcLabels = {
      tesseract: "Source: Tesseract OCR",
      synthetic_demo_sidecar: "Source: Demo Sidecar (No Tesseract)",
      manual_input: "Source: Manual Input",
      unavailable: "Source: Geometry Only",
    };
    $("fieldSourcePill").textContent = srcLabels[ocr.field_source] || `Source: ${ocr.field_source}`;
    const pairs = [
      ["Amount", fields.amount ? `₹${fields.amount}` : "—"],
      ["Payee", fields.payee || "—"],
      ["Date / Time", fields.date_time || "—"],
      ["UPI Handle", fields.upi_handle || "—"],
      ["UTR / Ref ID", fields.utr || "—"],
      ["Status", fields.status || "—"],
    ];
    $("fieldsGrid").innerHTML = pairs.map(([k, v]) => `<div class="field-item"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`).join("");
    $("ocrMessage").textContent = ocr.tesseract_message || "";

    // Gemini summary
    const gem = report.gemini || {};
    const gPill = $("geminiStatusPill");
    if (gem.status === "ok") { gPill.textContent = `Active (${gem.model})`; gPill.className = "pill pill-pass"; }
    else if (gem.status === "error") { gPill.textContent = "Fallback"; gPill.className = "pill pill-warn"; }
    else { gPill.textContent = "Disabled (Offline)"; gPill.className = "pill pill-muted"; }
    $("geminiBody").textContent = gem.summary || "";

    renderChecklist();
  }

  function updateViewerImages() {
    if (!state.currentReport) return;
    const urls = state.currentReport.artifact_urls;
    const meta = MAP_META[state.activeMap] || MAP_META.ela;
    const mapUrl = urls[state.activeMap] || urls.ela;
    $("imgOriginal").src = urls.original;
    $("imgForensic").src = mapUrl;
    $("forensicCaption").textContent = meta.caption;
    $("mapExplanation").textContent = meta.desc;
    $("splitBase").src = urls.original;
    $("splitTop").src = mapUrl;
    $("splitLeftLabel").textContent = meta.short;
    syncSplitWidth();
  }

  function syncSplitWidth() {
    const pct = Number($("splitRange").value || 50);
    $("splitOverlay").style.width = `${pct}%`;
    $("splitHandle").style.left = `${pct}%`;
    if ($("splitBase").clientWidth > 0) $("splitTop").style.width = `${$("splitBase").clientWidth}px`;
  }

  function renderChecklist() {
    if (!state.currentReport) return;
    const list = (state.currentReport.checklist || []).filter((item) => {
      if (state.activeFilter === "issues") return item.status === "fail" || item.status === "warning";
      if (state.activeFilter === "neutral") return item.status === "neutral";
      return true;
    });
    const wrap = $("auditChecklist");
    if (!list.length) {
      wrap.innerHTML = `<p class="drop-hint">No items match '${escapeHtml(state.activeFilter)}'.</p>`;
      return;
    }
    const badgeMap = { pass: ["pill-pass", "PASS"], neutral: ["pill-neutral", "NEUTRAL"], warning: ["pill-warn", "WARN"], fail: ["pill-fail", "FAIL"] };
    wrap.innerHTML = list.map((item) => {
      const [cls, txt] = badgeMap[item.status] || ["pill-muted", item.status.toUpperCase()];
      const pts = Number(item.points || 0);
      return `
        <div class="check-row">
          <span class="pill ${cls}">${txt}</span>
          <div class="check-main">
            <div class="check-title"><span>${escapeHtml(item.label)}</span><span class="check-cat">${escapeHtml(item.category)}</span></div>
            <div class="check-val">${escapeHtml(item.value)}</div>
            <p class="check-note">${escapeHtml(item.note)}</p>
          </div>
          <div class="check-pts ${pts > 0 ? "pts-pos" : "pts-zero"}">${pts > 0 ? `+${pts.toFixed(pts % 1 ? 1 : 0)} pts` : "0 pts"}</div>
        </div>`;
    }).join("");
  }

  // ── Ask Gemini Q&A ──
  async function askGemini(question) {
    if (!state.currentReport) return;
    const ansBox = $("askAiAnswer");
    ansBox.classList.remove("hidden");
    ansBox.textContent = "Asking Gemini…";
    try {
      const res = await fetch("/api/ask-ai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: state.currentReport.run_id, question }),
      });
      const data = await res.json();
      ansBox.textContent = data.answer || data.error || "No response.";
    } catch (e) {
      ansBox.textContent = `Request failed: ${e.message}`;
    }
  }

  // ── Batch Scan ──
  async function runBatchScan(useSamples = false) {
    clearError("batchError");
    const fd = new FormData();
    if (useSamples) {
      fd.append("use_samples", "1");
    } else {
      const files = $("batchInput").files;
      if (!files || !files.length) { showError("Select 1–10 receipt images first.", "batchError"); return; }
      Array.from(files).slice(0, 10).forEach((f) => fd.append("files", f));
    }

    const wrap = $("batchResults");
    wrap.classList.remove("hidden");
    wrap.innerHTML = '<p class="drop-hint">Scanning batch across ELA, Noise, Ghost, Copy-Move &amp; Local AI…</p>';
    try {
      const res = await fetch("/api/batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Batch scan failed");
      wrap.innerHTML = (data.results || []).map((r) => {
        const cls = r.risk_band === "High" ? "pill-fail" : r.risk_band === "Medium" ? "pill-warn" : "pill-pass";
        return `
          <div class="batch-card">
            <img class="batch-thumb zoomable" src="${escapeHtml(r.overlay)}" alt="${escapeHtml(r.filename)}" />
            <div class="batch-info">
              <div class="batch-name">${escapeHtml(r.filename)}</div>
              <div style="margin:4px 0; display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
                <span class="pill ${cls}">${r.risk_score}/100 • ${escapeHtml(r.risk_band)}</span>
                ${r.ml_probability != null ? `<span class="pill pill-info">AI: ${r.ml_probability}%</span>` : ""}
                ${r.batch_duplicate_note ? `<span class="pill pill-fail">Duplicate</span>` : ""}
              </div>
              <div class="batch-meta">
                ${r.amount ? `₹${escapeHtml(r.amount)} • ` : ""}${r.utr ? `UTR: ${escapeHtml(r.utr)} • ` : ""}${r.processing_ms} ms
              </div>
              ${r.batch_duplicate_note ? `<div class="batch-meta" style="color:#fca5a5;">${escapeHtml(r.batch_duplicate_note)}</div>` : ""}
              <div style="margin-top:6px; display:flex; gap:6px;">
                <a class="btn btn-secondary btn-xs" href="${escapeHtml(r.export_json)}" download>JSON</a>
                <a class="btn btn-secondary btn-xs" href="${escapeHtml(r.export_csv)}" download>CSV</a>
              </div>
            </div>
          </div>`;
      }).join("");
      wrap.querySelectorAll(".zoomable").forEach((im) => im.addEventListener("click", () => openLightbox(im.src)));
    } catch (e) {
      wrap.classList.add("hidden");
      showError(e.message, "batchError");
    }
  }

  // ── SQLite History ──
  async function loadHistory() {
    const band = $("historyBand").value;
    const q = $("historySearch").value.trim();
    const res = await fetch(`/api/history?band=${encodeURIComponent(band)}&q=${encodeURIComponent(q)}`);
    const data = await res.json();
    const st = data.stats || {};
    $("historyKpis").innerHTML = `
      <div class="metric-chip"><span>Total Scans</span><strong>${st.total || 0}</strong></div>
      <div class="metric-chip"><span>Low Risk</span><strong style="color:var(--low)">${st.low || 0}</strong></div>
      <div class="metric-chip"><span>Medium Risk</span><strong style="color:var(--medium)">${st.medium || 0}</strong></div>
      <div class="metric-chip"><span>High Risk</span><strong style="color:var(--high)">${st.high || 0}</strong></div>
      <div class="metric-chip"><span>Replay Alerts</span><strong style="color:#fca5a5">${st.replay_alerts || 0}</strong></div>
    `;
    const rows = data.scans || [];
    const body = $("historyBody");
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="8" class="drop-hint">No matching scan records yet.</td></tr>';
      return;
    }
    body.innerHTML = rows.map((r) => {
      const cls = r.risk_band === "High" ? "pill-fail" : r.risk_band === "Medium" ? "pill-warn" : "pill-pass";
      const replayTxt = r.is_sample ? "Demo" : (r.replay_flag !== "none" ? r.replay_flag.replace("_", " ") : "Clean");
      const replayCls = !r.is_sample && r.replay_flag !== "none" ? "pill-fail" : "pill-muted";
      return `
        <tr>
          <td>${escapeHtml((r.created_at || "").slice(0, 16).replace("T", " "))}</td>
          <td>${escapeHtml(r.filename)}</td>
          <td><span class="pill ${cls}">${r.final_score} (${escapeHtml(r.risk_band)})</span></td>
          <td>${Number(r.ml_probability || 0).toFixed(1)}%</td>
          <td>${r.amount ? `₹${escapeHtml(r.amount)}` : "—"}</td>
          <td><code>${escapeHtml(r.utr || "—")}</code></td>
          <td><span class="pill ${replayCls}">${escapeHtml(replayTxt)}</span></td>
          <td><button type="button" class="btn btn-secondary btn-xs del-scan" data-id="${escapeHtml(r.run_id)}">✕</button></td>
        </tr>`;
    }).join("");
    body.querySelectorAll(".del-scan").forEach((b) => {
      b.addEventListener("click", async () => {
        await fetch(`/api/history/${encodeURIComponent(b.dataset.id)}`, { method: "DELETE" });
        loadHistory();
      });
    });
  }

  // ── AI Model Lab ──
  async function loadModelLab() {
    const data = await (await fetch("/api/model")).json();
    if (!data.available) {
      $("modelSubtitle").textContent = data.message || "Model not trained yet.";
      return;
    }
    const cv = data.cv_metrics || {};
    $("modelSubtitle").textContent = `${data.algorithm} • ${data.samples} balanced samples (${data.genuine_count} genuine / ${data.tampered_count} tampered) • Trained in ${data.training_time_sec}s`;
    $("modelKpis").innerHTML = `
      <div class="metric-chip"><span>CV Accuracy</span><strong style="color:var(--low)">${cv.accuracy}%</strong></div>
      <div class="metric-chip"><span>Precision</span><strong>${cv.precision}%</strong></div>
      <div class="metric-chip"><span>Recall</span><strong>${cv.recall}%</strong></div>
      <div class="metric-chip"><span>F1 Score</span><strong>${cv.f1}%</strong></div>
      <div class="metric-chip"><span>ROC-AUC</span><strong>${cv.roc_auc}</strong></div>
    `;
    const cm = cv.confusion_matrix || {};
    $("confusionMatrix").innerHTML = `
      <div class="cm-cell cm-good"><strong>${cm.tn ?? 0}</strong><span>True Genuine (TN)</span></div>
      <div class="cm-cell cm-bad"><strong>${cm.fp ?? 0}</strong><span>False Alarm (FP)</span></div>
      <div class="cm-cell cm-bad"><strong>${cm.fn ?? 0}</strong><span>Missed Fake (FN)</span></div>
      <div class="cm-cell cm-good"><strong>${cm.tp ?? 0}</strong><span>Caught Tampered (TP)</span></div>
    `;
    $("modelNote").textContent = data.note || "";
    const top = (data.feature_importances || []).slice(0, 8);
    const maxPct = Math.max(10, ...top.map((i) => i.importance_pct));
    $("featureImportances").innerHTML = top.map((item) => `
      <div class="subscore-item">
        <div class="subscore-label"><span>${escapeHtml(item.label)}</span><strong>${item.importance_pct}% (w=${item.weight >= 0 ? "+" : ""}${item.weight})</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(item.importance_pct / maxPct) * 100}%; background:var(--accent-2)"></div></div>
      </div>`).join("");
  }

  async function retrainModel() {
    const btn = $("retrainBtn");
    btn.disabled = true;
    btn.querySelector(".btn-label").textContent = "Training…";
    $("retrainSpinner").classList.remove("hidden");
    try {
      await fetch("/api/model/retrain", { method: "POST" });
      await loadModelLab();
      await loadStatus();
    } finally {
      btn.disabled = false;
      btn.querySelector(".btn-label").textContent = "Retrain Model Live";
      $("retrainSpinner").classList.add("hidden");
    }
  }

  // ── Lightbox ──
  function openLightbox(src) {
    if (!src) return;
    $("lightboxImg").src = src;
    $("lightbox").classList.remove("hidden");
  }
  function closeLightbox() { $("lightbox").classList.add("hidden"); }

  // ── Events ──
  function init() {
    document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

    const dropzone = $("dropzone");
    const fileInput = $("fileInput");
    dropzone.addEventListener("click", (e) => { if (e.target.id !== "clearFileBtn") fileInput.click(); });
    dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
    fileInput.addEventListener("change", () => fileInput.files[0] && handleChosenFile(fileInput.files[0]));
    ["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); }));
    ["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
    dropzone.addEventListener("drop", (e) => e.dataTransfer?.files?.[0] && handleChosenFile(e.dataTransfer.files[0]));
    $("clearFileBtn").addEventListener("click", (e) => { e.stopPropagation(); clearSelection(); });
    $("analyzeForm").addEventListener("submit", (e) => { e.preventDefault(); runAnalysis(); });

    document.querySelectorAll("[data-map]").forEach((btn) => btn.addEventListener("click", () => {
      document.querySelectorAll("[data-map]").forEach((b) => b.classList.toggle("active", b === btn));
      state.activeMap = btn.dataset.map;
      updateViewerImages();
    }));

    document.querySelectorAll("[data-view]").forEach((btn) => btn.addEventListener("click", () => {
      document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b === btn));
      state.activeView = btn.dataset.view;
      const isSplit = state.activeView === "split";
      $("sideBySideView").classList.toggle("hidden", isSplit);
      $("splitSliderView").classList.toggle("hidden", !isSplit);
      if (isSplit) setTimeout(syncSplitWidth, 20);
    }));

    $("splitRange").addEventListener("input", syncSplitWidth);
    $("splitBase").addEventListener("load", syncSplitWidth);
    window.addEventListener("resize", () => state.activeView === "split" && syncSplitWidth());

    document.querySelectorAll("#auditFilter [data-filter]").forEach((btn) => btn.addEventListener("click", () => {
      document.querySelectorAll("#auditFilter [data-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      state.activeFilter = btn.dataset.filter;
      renderChecklist();
    }));

    $("printReportBtn").addEventListener("click", () => window.print());

    document.querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => {
      $("askAiInput").value = b.dataset.q;
      askGemini(b.dataset.q);
    }));
    $("askAiForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = $("askAiInput").value.trim();
      if (q) askGemini(q);
    });

    $("batchForm").addEventListener("submit", (e) => { e.preventDefault(); runBatchScan(false); });
    $("batchSamplesBtn").addEventListener("click", () => runBatchScan(true));
    $("historySearch").addEventListener("input", loadHistory);
    $("historyBand").addEventListener("change", loadHistory);
    $("clearHistoryBtn").addEventListener("click", async () => {
      await fetch("/api/history/clear", { method: "POST" });
      loadHistory();
    });
    $("retrainBtn").addEventListener("click", retrainModel);

    document.querySelectorAll(".zoomable").forEach((im) => im.addEventListener("click", () => openLightbox(im.src)));
    $("lightboxClose").addEventListener("click", closeLightbox);
    $("lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") closeLightbox(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });

    loadStatus();
    loadSamples();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
