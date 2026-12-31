/* SentinelFlow AI — Frontend Controller & Interactive Canvas Charts */

const STATE = {
  overview: null,
  queuePage: 1,
  queueTotalPages: 1,
  activeTxId: null,
  batchCsvOutput: null,
};

const PRESETS = {
  normal: {
    transaction_amount: 1450,
    customer_avg_amount: 1800,
    transaction_hour: 14,
    distance_from_home_km: 4.5,
    tx_velocity_1h: 1,
    device_trust_score: 0.94,
    is_international: 0,
    merchant_category: "Grocery",
    channel: "POS_Chip",
    account_tenure_days: 1120,
  },
  crypto: {
    transaction_amount: 64500,
    customer_avg_amount: 2800,
    transaction_hour: 2,
    distance_from_home_km: 410,
    tx_velocity_1h: 8,
    device_trust_score: 0.21,
    is_international: 1,
    merchant_category: "Crypto_Exchange",
    channel: "Online_Web",
    account_tenure_days: 95,
  },
  travel: {
    transaction_amount: 128000,
    customer_avg_amount: 4200,
    transaction_hour: 23,
    distance_from_home_km: 3100,
    tx_velocity_1h: 4,
    device_trust_score: 0.18,
    is_international: 1,
    merchant_category: "Luxury_Goods",
    channel: "Online_Web",
    account_tenure_days: 420,
  },
  stealth: {
    transaction_amount: 14200,
    customer_avg_amount: 2100,
    transaction_hour: 3,
    distance_from_home_km: 125,
    tx_velocity_1h: 5,
    device_trust_score: 0.44,
    is_international: 0,
    merchant_category: "Online_Gaming",
    channel: "Mobile_App",
    account_tenure_days: 260,
  },
};

function fmtInr(num) {
  return "₹" + Number(num).toLocaleString("en-IN", { maximumFractionDigits: 0 });
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, rect.width || 560);
  const h = Number(canvas.getAttribute("height")) || 250;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawScoreHistogram(histData, threshold) {
  const canvas = document.getElementById("scoreHistCanvas");
  if (!canvas || !histData) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 18, right: 16, bottom: 36, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const maxNorm = Math.max(...histData.map((d) => d.normal), 1);
  const maxFraud = Math.max(...histData.map((d) => d.fraud), 1);

  // Gridlines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
  }

  const bw = pw / histData.length;
  histData.forEach((d, i) => {
    const x = pad.left + i * bw;
    // Normalized relative bars (Normal on left half of bin, Fraud scaled to right half so both are clearly visible)
    const nh = (d.normal / maxNorm) * ph;
    const fh = (d.fraud / maxFraud) * ph;

    ctx.fillStyle = "rgba(59, 130, 246, 0.68)";
    ctx.fillRect(x + 1, pad.top + ph - nh, Math.max(2, bw * 0.45), nh);

    ctx.fillStyle = "rgba(239, 68, 68, 0.85)";
    ctx.fillRect(x + bw * 0.48, pad.top + ph - fh, Math.max(2, bw * 0.45), fh);

    if (i % 4 === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(String(i * 5), x + bw / 2, h - 12);
    }
  });

  // Threshold vertical line
  const tx = pad.left + (threshold / 100) * pw;
  ctx.strokeStyle = "#f59e0b";
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(tx, pad.top);
  ctx.lineTo(tx, pad.top + ph);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#fcd34d";
  ctx.font = "bold 11px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`Cutoff ${threshold}`, Math.min(tx + 5, w - 75), pad.top + 12);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Composite Anomaly Score (0–100) [Blue: Normal | Red: Fraud]", w / 2, h - 2);
}

function drawScatter(points) {
  const canvas = document.getElementById("scatterCanvas");
  if (!canvas || !points) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 18, right: 16, bottom: 36, left: 54 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const maxDist = Math.max(...points.map((p) => p.distance), 1000);
  const maxAmt = Math.max(...points.map((p) => p.amount), 50000);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();

    const amtVal = Math.round(((4 - i) / 4) * (maxAmt / 1000));
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`₹${amtVal}k`, pad.left - 6, y + 4);
  }

  // Draw normal first, fraud on top
  points
    .filter((p) => p.is_fraud === 0)
    .forEach((p) => {
      const x = pad.left + (p.distance / maxDist) * pw;
      const y = pad.top + ph - (p.amount / maxAmt) * ph;
      ctx.fillStyle = "rgba(59, 130, 246, 0.42)";
      ctx.beginPath();
      ctx.arc(x, y, 2.7, 0, Math.PI * 2);
      ctx.fill();
    });

  points
    .filter((p) => p.is_fraud === 1)
    .forEach((p) => {
      const x = pad.left + (p.distance / maxDist) * pw;
      const y = pad.top + ph - (p.amount / maxAmt) * ph;
      ctx.fillStyle = "rgba(239, 68, 68, 0.88)";
      ctx.beginPath();
      ctx.arc(x, y, 3.8, 0, Math.PI * 2);
      ctx.fill();
    });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Distance from Home (km)", w / 2, h - 8);
}

function drawHourlyChart(hourlyStats) {
  const canvas = document.getElementById("hourlyCanvas");
  if (!canvas || !hourlyStats) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 18, right: 14, bottom: 34, left: 44 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const rates = hourlyStats.map((d) => (d.total > 0 ? (d.fraud / d.total) * 100 : 0));
  const maxRate = Math.max(...rates, 10);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(((4 - i) / 4) * maxRate)}%`, pad.left - 6, y + 4);
  }

  const bw = pw / hourlyStats.length;
  hourlyStats.forEach((d, i) => {
    const r = rates[i];
    const bh = (r / maxRate) * ph;
    const x = pad.left + i * bw + 2;
    const y = pad.top + ph - bh;
    const isNight = [0, 1, 2, 3, 4, 23].includes(d.hour);
    ctx.fillStyle = isNight ? "rgba(245, 158, 11, 0.88)" : "rgba(56, 189, 248, 0.72)";
    ctx.fillRect(x, y, Math.max(4, bw - 4), bh);

    if (i % 3 === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${String(d.hour).padStart(2, "0")}h`, x + bw / 2 - 2, h - 10);
    }
  });
}

function drawCategoryChart(catStats) {
  const canvas = document.getElementById("categoryCanvas");
  if (!canvas || !catStats) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const sorted = [...catStats].sort((a, b) => a.fraud_rate_pct - b.fraud_rate_pct);
  const pad = { top: 10, right: 44, bottom: 22, left: 118 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const maxRate = Math.max(...sorted.map((c) => c.fraud_rate_pct), 5);
  const rowH = ph / sorted.length;

  sorted.forEach((c, i) => {
    const y = pad.top + i * rowH + 3;
    const bh = Math.max(8, rowH - 6);
    const bw = (c.fraud_rate_pct / maxRate) * pw;

    ctx.fillStyle = c.fraud_rate_pct >= 5 ? "rgba(239, 68, 68, 0.85)" : "rgba(59, 130, 246, 0.78)";
    ctx.fillRect(pad.left, y, bw, bh);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(c.category, pad.left - 8, y + bh / 2 + 4);

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "left";
    ctx.fillText(`${c.fraud_rate_pct.toFixed(1)}%`, pad.left + bw + 6, y + bh / 2 + 4);
  });
}

function drawCurves(canvasId, modelEval, type) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !modelEval) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText((1 - i * 0.25).toFixed(2), pad.left - 6, y + 4);
  }

  if (type === "roc") {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const colors = {
    "Isolation Forest": "#3b82f6",
    "Local Outlier Factor (LOF)": "#10b981",
    "Mahalanobis Distance": "#f59e0b",
    "Hybrid Ensemble (IF + LOF + Maha)": "#ef4444",
  };

  let legendY = pad.top + ph - 14;
  Object.entries(modelEval).forEach(([name, data]) => {
    const xs = type === "roc" ? data.roc_curve.fpr : data.pr_curve.recall;
    const ys = type === "roc" ? data.roc_curve.tpr : data.pr_curve.precision;
    ctx.strokeStyle = colors[name] || "#fff";
    ctx.lineWidth = name.includes("Hybrid") ? 2.8 : 1.7;
    ctx.beginPath();
    xs.forEach((xv, idx) => {
      const x = pad.left + xv * pw;
      const y = pad.top + ph - ys[idx] * ph;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Legend box
    const metricVal = type === "roc" ? `AUC ${data.roc_auc.toFixed(3)}` : `AP ${data.pr_auc.toFixed(3)}`;
    ctx.fillStyle = colors[name];
    ctx.fillRect(pad.left + 12, legendY - 8, 12, 3);
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${name} (${metricVal})`, pad.left + 30, legendY - 3);
    legendY -= 17;
  });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(type === "roc" ? "False Positive Rate" : "Recall", w / 2, h - 8);
}

async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  STATE.overview = data;

  const eda = data.metrics.eda_summary;
  const ensemble = data.metrics.model_evaluation["Hybrid Ensemble (IF + LOF + Maha)"];
  const cleanStats = data.metrics.cleaning_stats;

  document.getElementById("kpiTotal").textContent = eda.total_transactions.toLocaleString();
  document.getElementById("kpiTotalMeta").textContent =
    `${cleanStats.raw_rows} raw -> ${cleanStats.clean_rows} clean (${cleanStats.duplicates_removed} dups removed)`;

  document.getElementById("kpiFlagged").textContent = data.live_queue.flagged_total;
  document.getElementById("kpiFlaggedMeta").textContent =
    `Fraud rate ${eda.fraud_rate_pct}% (${eda.fraud_transactions} true frauds)`;

  document.getElementById("kpiF1").textContent =
    `${(ensemble.f1_score * 100).toFixed(1)}% / ${ensemble.roc_auc.toFixed(3)}`;
  document.getElementById("kpiF1Meta").textContent =
    `Precision ${(ensemble.precision * 100).toFixed(1)}% • Recall ${(ensemble.recall * 100).toFixed(1)}%`;

  document.getElementById("kpiProtected").textContent = fmtInr(eda.prevented_loss_inr);
  document.getElementById("kpiProtectedMeta").textContent =
    `Out of ${fmtInr(eda.fraud_volume_inr)} total fraud exposure`;

  document.getElementById("kpiPending").textContent = data.live_queue.pending_review;
  document.getElementById("kpiPendingMeta").textContent = `${data.live_queue.confirmed_fraud} confirmed by analysts`;

  document.getElementById("thresholdPill").textContent = `Cutoff: ${data.metrics.ensemble_threshold}`;
  document.getElementById("headerStatusText").textContent =
    `Ensemble Active • Cutoff ${data.metrics.ensemble_threshold}`;

  // Feature Profile Table
  const fpBody = document.querySelector("#featureProfileTable tbody");
  fpBody.innerHTML = "";
  Object.entries(eda.feature_comparison).forEach(([feat, vals]) => {
    const iqrInfo = data.metrics.iqr_outlier_profile[feat];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${feat}</code></td>
      <td>${vals.normal_mean.toLocaleString()}</td>
      <td>${vals.normal_median.toLocaleString()}</td>
      <td class="text-rose"><strong>${vals.fraud_mean.toLocaleString()}</strong></td>
      <td>${vals.fraud_median.toLocaleString()}</td>
      <td>${iqrInfo ? `${iqrInfo.outlier_count} (${iqrInfo.outlier_pct}%)` : "—"}</td>
    `;
    fpBody.appendChild(tr);
  });

  // Model Benchmark Table
  const mbBody = document.querySelector("#modelBenchmarkTable tbody");
  mbBody.innerHTML = "";
  Object.entries(data.metrics.model_evaluation).forEach(([name, m]) => {
    const tr = document.createElement("tr");
    if (name.includes("Hybrid")) tr.classList.add("highlight-row");
    tr.innerHTML = `
      <td><strong>${name}</strong></td>
      <td>${(m.precision * 100).toFixed(2)}%</td>
      <td>${(m.recall * 100).toFixed(2)}%</td>
      <td><strong>${(m.f1_score * 100).toFixed(2)}%</strong></td>
      <td>${(m.specificity * 100).toFixed(2)}%</td>
      <td>${(m.false_positive_rate * 100).toFixed(2)}%</td>
      <td>${m.roc_auc.toFixed(4)}</td>
      <td>${m.pr_auc.toFixed(4)}</td>
    `;
    mbBody.appendChild(tr);
  });

  // Confusion Matrix Grid
  const cm = ensemble.confusion_matrix;
  document.getElementById("confusionMatrixGrid").innerHTML = `
    <div class="cm-cell good"><div class="cm-tag">True Negatives (TN)</div><div class="cm-val">${cm.tn}</div><div>Correct Normal Cleared</div></div>
    <div class="cm-cell warn"><div class="cm-tag">False Positives (FP)</div><div class="cm-val">${cm.fp}</div><div>Normal Flagged for Review</div></div>
    <div class="cm-cell warn"><div class="cm-tag">False Negatives (FN)</div><div class="cm-val">${cm.fn}</div><div>Missed Fraud Edge Cases</div></div>
    <div class="cm-cell good"><div class="cm-tag">True Positives (TP)</div><div class="cm-val">${cm.tp}</div><div>Frauds Caught by Ensemble</div></div>
  `;

  renderActiveTabCharts();
}

function renderActiveTabCharts() {
  if (!STATE.overview) return;
  const activeTab = document.querySelector(".tab-btn.active")?.dataset.tab;
  if (activeTab === "overview") {
    drawScoreHistogram(STATE.overview.score_histogram, STATE.overview.metrics.ensemble_threshold);
    drawScatter(STATE.overview.scatter_points);
    drawHourlyChart(STATE.overview.metrics.eda_summary.hourly_stats);
    drawCategoryChart(STATE.overview.metrics.eda_summary.category_stats);
  } else if (activeTab === "models") {
    drawCurves("rocCanvas", STATE.overview.metrics.model_evaluation, "roc");
    drawCurves("prCanvas", STATE.overview.metrics.model_evaluation, "pr");
  }
}

function statusPillClass(status) {
  if (status.includes("Confirmed")) return "Confirmed";
  if (status.includes("Cleared")) return "Cleared";
  if (status.includes("Escalated")) return "Escalated";
  return "Pending";
}

async function loadQueue() {
  const search = document.getElementById("queueSearch").value;
  const tier = document.getElementById("queueTier").value;
  const status = document.getElementById("queueStatus").value;
  const flaggedOnly = document.getElementById("queueFlaggedOnly").checked;

  const params = new URLSearchParams({
    search,
    risk_tier: tier,
    status,
    flagged_only: String(flaggedOnly),
    page: String(STATE.queuePage),
    page_size: "12",
  });

  const res = await fetch(`/api/transactions?${params.toString()}`);
  const data = await res.json();
  STATE.queueTotalPages = data.total_pages;

  document.getElementById("queueMeta").textContent = `${data.total.toLocaleString()} matching records`;
  document.getElementById("pageInfo").textContent = `Page ${data.page} of ${data.total_pages}`;

  const tbody = document.querySelector("#queueTable tbody");
  tbody.innerHTML = "";

  data.items.forEach((tx) => {
    const scoreColor =
      tx.anomaly_score >= 80 ? "#ef4444" : tx.anomaly_score >= 60 ? "#f59e0b" : tx.anomaly_score >= 38 ? "#38bdf8" : "#10b981";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${tx.transaction_id}</strong><br><span class="muted">${tx.timestamp}</span></td>
      <td>${tx.customer_id}<br><span class="muted">${tx.location}</span></td>
      <td><strong>${fmtInr(tx.transaction_amount)}</strong><br><span class="muted">Avg ${fmtInr(tx.customer_avg_amount)}</span></td>
      <td>${tx.merchant_category}<br><span class="muted">${tx.channel}</span></td>
      <td>${Number(tx.distance_from_home_km).toFixed(0)} km<br><span class="muted">${tx.tx_velocity_1h} tx/hr</span></td>
      <td>
        <div class="score-bar-wrap">
          <div class="score-bar"><div class="score-bar-fill" style="width:${tx.anomaly_score}%;background:${scoreColor}"></div></div>
          <strong>${tx.anomaly_score.toFixed(1)}</strong>
        </div>
      </td>
      <td><span class="tier-pill ${tx.risk_tier}">${tx.risk_tier}</span></td>
      <td style="max-width:230px;font-size:0.78rem;color:#cbd5e1">${tx.anomaly_reasons}</td>
      <td><span class="status-pill ${statusPillClass(tx.analyst_status)}">${tx.analyst_status}</span></td>
      <td><button class="btn btn-ghost btn-sm inspect-btn">Inspect</button></td>
    `;
    tr.querySelector(".inspect-btn").addEventListener("click", () => openTxModal(tx));
    tbody.appendChild(tr);
  });
}

function openTxModal(tx) {
  STATE.activeTxId = tx.transaction_id;
  document.getElementById("modalTitle").textContent = `${tx.transaction_id} — ${tx.risk_tier} Risk`;
  document.getElementById("modalSubtitle").textContent = `${tx.customer_id} • ${tx.timestamp} • ${tx.location}`;
  document.getElementById("analystNoteInput").value = tx.analyst_note || "";

  document.getElementById("modalBody").innerHTML = `
    <div class="kv-grid">
      <div class="kv-box"><span>Transaction Amount</span><strong>${fmtInr(tx.transaction_amount)} (${Number(tx.amount_to_avg_ratio).toFixed(1)}x avg)</strong></div>
      <div class="kv-box"><span>Composite Anomaly Score</span><strong>${tx.anomaly_score.toFixed(2)} / 100</strong></div>
      <div class="kv-box"><span>Isolation Forest Score</span><strong>${Number(tx.if_score).toFixed(1)} / 100</strong></div>
      <div class="kv-box"><span>LOF / Mahalanobis Scores</span><strong>LOF ${Number(tx.lof_score).toFixed(1)} • Maha ${Number(tx.maha_score).toFixed(1)}</strong></div>
      <div class="kv-box"><span>Geolocation &amp; Velocity</span><strong>${Number(tx.distance_from_home_km).toFixed(1)} km • ${tx.tx_velocity_1h} tx/hr</strong></div>
      <div class="kv-box"><span>Device Trust &amp; Cross-Border</span><strong>${tx.device_trust_score} • ${tx.is_international ? "International" : "Domestic"}</strong></div>
    </div>
    <div class="action-callout">
      <div class="callout-title">Prescriptive System Recommendation</div>
      <div class="callout-text">${tx.recommended_action}</div>
    </div>
    <div>
      <div class="callout-title" style="margin-bottom:6px;">Triggered Anomaly Drivers</div>
      <div class="reason-chips">
        ${tx.anomaly_reasons.split(" | ").map((r) => `<span class="reason-chip">${r}</span>`).join("")}
      </div>
    </div>
  `;
  document.getElementById("txModal").classList.remove("hidden");
}

function closeTxModal() {
  document.getElementById("txModal").classList.add("hidden");
  STATE.activeTxId = null;
}

async function submitAnalystDecision(status) {
  if (!STATE.activeTxId) return;
  const note = document.getElementById("analystNoteInput").value;
  await fetch(`/api/transactions/${STATE.activeTxId}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, note }),
  });
  closeTxModal();
  await Promise.all([loadQueue(), loadOverview()]);
}

async function runSimulation(e) {
  if (e) e.preventDefault();
  const payload = {
    transaction_amount: Number(document.getElementById("simAmount").value),
    customer_avg_amount: Number(document.getElementById("simAvg").value),
    transaction_hour: Number(document.getElementById("simHour").value),
    distance_from_home_km: Number(document.getElementById("simDist").value),
    tx_velocity_1h: Number(document.getElementById("simVel").value),
    device_trust_score: Number(document.getElementById("simTrust").value),
    merchant_category: document.getElementById("simCategory").value,
    channel: document.getElementById("simChannel").value,
    is_international: Number(document.getElementById("simIntl").value),
    account_tenure_days: Number(document.getElementById("simTenure").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  document.getElementById("simScoreValue").textContent = data.anomaly_score.toFixed(1);
  const pill = document.getElementById("simTierPill");
  pill.textContent = data.risk_tier;
  pill.className = `tier-pill ${data.risk_tier}`;

  const gauge = document.getElementById("gaugeFill");
  const maxArc = 251.2;
  gauge.style.strokeDashoffset = String(maxArc - (data.anomaly_score / 100) * maxArc);
  gauge.style.stroke =
    data.anomaly_score >= 80 ? "#ef4444" : data.anomaly_score >= 60 ? "#f59e0b" : data.anomaly_score >= 38 ? "#38bdf8" : "#10b981";

  document.getElementById("simActionText").textContent = data.recommended_action;
  document.getElementById("simIfScore").textContent = `${data.if_score.toFixed(1)} / 100`;
  document.getElementById("simLofScore").textContent = `${data.lof_score.toFixed(1)} / 100`;
  document.getElementById("simMahaScore").textContent = `${data.maha_score.toFixed(1)} / 100`;

  document.getElementById("simFactorsList").innerHTML = data.factors
    .map(
      (f) => `
    <div class="factor-row">
      <div class="factor-head"><span>${f.name}</span><span>${f.intensity}%</span></div>
      <div class="factor-track"><div class="factor-fill" style="width:${f.intensity}%"></div></div>
    </div>`
    )
    .join("");

  document.getElementById("simReasons").innerHTML = data.anomaly_reasons
    .map((r) => `<span class="reason-chip">${r}</span>`)
    .join("");
}

async function runBatchUpload() {
  const input = document.getElementById("batchFileInput");
  if (!input.files || input.files.length === 0) {
    alert("Please choose a CSV file first (or download the Sample CSV).");
    return;
  }
  const file = input.files[0];
  const csvText = await file.text();

  const res = await fetch("/api/batch-score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: file.name, csv_content: csvText }),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Batch scoring failed.");
    return;
  }

  STATE.batchCsvOutput = data.csv_content;
  const summaryEl = document.getElementById("batchSummary");
  summaryEl.classList.remove("hidden");
  summaryEl.innerHTML = `
    <div class="batch-stat"><span>Rows Screened</span><strong>${data.total_rows}</strong></div>
    <div class="batch-stat"><span>Anomalies Flagged</span><strong class="text-rose">${data.flagged_count} (${data.flagged_pct}%)</strong></div>
    <div class="batch-stat"><span>Mean Anomaly Score</span><strong>${data.avg_score} / 100</strong></div>
  `;

  document.getElementById("batchResultsCard").classList.remove("hidden");
  const tbody = document.querySelector("#batchTable tbody");
  tbody.innerHTML = "";
  data.rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${r.transaction_id}</strong></td>
      <td>${fmtInr(r.transaction_amount)}</td>
      <td>${r.merchant_category}</td>
      <td>${Number(r.distance_from_home_km).toFixed(1)}</td>
      <td>${r.tx_velocity_1h}</td>
      <td><strong>${Number(r.anomaly_score).toFixed(1)}</strong></td>
      <td><span class="tier-pill ${r.risk_tier}">${r.risk_tier}</span></td>
      <td>${r.recommended_action}</td>
      <td style="font-size:0.78rem;color:#cbd5e1">${r.anomaly_reasons}</td>
    `;
    tbody.appendChild(tr);
  });
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      renderActiveTabCharts();
    });
  });

  ["queueSearch", "queueTier", "queueStatus", "queueFlaggedOnly"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      STATE.queuePage = 1;
      loadQueue();
    });
    document.getElementById(id).addEventListener("change", () => {
      STATE.queuePage = 1;
      loadQueue();
    });
  });

  document.getElementById("prevPageBtn").addEventListener("click", () => {
    if (STATE.queuePage > 1) {
      STATE.queuePage -= 1;
      loadQueue();
    }
  });
  document.getElementById("nextPageBtn").addEventListener("click", () => {
    if (STATE.queuePage < STATE.queueTotalPages) {
      STATE.queuePage += 1;
      loadQueue();
    }
  });

  document.getElementById("closeModalBtn").addEventListener("click", closeTxModal);
  document.getElementById("closeModalBackdrop").addEventListener("click", closeTxModal);
  document.querySelectorAll(".decision-btn").forEach((btn) => {
    btn.addEventListener("click", () => submitAnalystDecision(btn.dataset.status));
  });

  document.getElementById("simForm").addEventListener("submit", runSimulation);
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      document.getElementById("simAmount").value = p.transaction_amount;
      document.getElementById("simAvg").value = p.customer_avg_amount;
      document.getElementById("simHour").value = p.transaction_hour;
      document.getElementById("simDist").value = p.distance_from_home_km;
      document.getElementById("simVel").value = p.tx_velocity_1h;
      document.getElementById("simTrust").value = p.device_trust_score;
      document.getElementById("simCategory").value = p.merchant_category;
      document.getElementById("simChannel").value = p.channel;
      document.getElementById("simIntl").value = p.is_international;
      document.getElementById("simTenure").value = p.account_tenure_days;
      runSimulation();
    });
  });

  document.getElementById("runBatchBtn").addEventListener("click", runBatchUpload);
  document.getElementById("downloadScoredCsvBtn").addEventListener("click", () => {
    if (!STATE.batchCsvOutput) return;
    const blob = new Blob([STATE.batchCsvOutput], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "batch_scored_anomalies.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  window.addEventListener("resize", () => renderActiveTabCharts());
}

document.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  await Promise.all([loadOverview(), loadQueue(), runSimulation()]);
});
