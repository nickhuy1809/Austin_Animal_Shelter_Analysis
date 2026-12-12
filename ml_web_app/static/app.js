/* Frontend logic for Austin Animal Center Long-Stay (>30d) Prediction Demo (§4.6) */

const state = {
  meta: null,
  charts: {},
  lastBatchRows: [],
  selectedRule: "Global Model Score",
};

const MONTH_NAMES = [
  "Tháng 1", "Tháng 2", "Tháng 3", "Tháng 4", "Tháng 5", "Tháng 6",
  "Tháng 7", "Tháng 8", "Tháng 9", "Tháng 10", "Tháng 11", "Tháng 12",
];

function fmtPct(v, digits = 1) {
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });
}

function populateSelect(id, items, labelFn = (x) => x) {
  const sel = document.getElementById(id);
  sel.innerHTML = "";
  items.forEach((val) => {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = labelFn(val);
    sel.appendChild(opt);
  });
}

function populateDatalist(id, items) {
  const dl = document.getElementById(id);
  dl.innerHTML = "";
  items.forEach((val) => {
    const opt = document.createElement("option");
    opt.value = val;
    dl.appendChild(opt);
  });
}

function updateAgePreview() {
  const val = Number(document.getElementById("age_value").value || 0);
  const mult = Number(document.getElementById("age_unit").value || 1);
  const days = Math.max(0, Math.round(val * mult));
  document.getElementById("age-days-preview").textContent = days.toLocaleString();
  return days;
}

function applyPreset(preset) {
  const v = preset.values;
  document.getElementById("animal_type").value = v.animal_type;
  document.getElementById("age_unit").value = "1";
  document.getElementById("age_value").value = v["age_upon_intake_(days)"];
  updateAgePreview();
  document.getElementById("intake_type").value = v.intake_type;
  document.getElementById("intake_condition").value = v.intake_condition;
  document.getElementById("sex_upon_intake").value = v.sex_upon_intake;
  document.getElementById("breed").value = v.breed;
  document.getElementById("color").value = v.color;
  document.getElementById("intake_month").value = String(v.intake_month);
  document.getElementById("intake_weekday").value = v.intake_weekday;
  document.getElementById("intake_hour").value = String(v.intake_hour);

  document.querySelectorAll(".preset-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === preset.id);
  });
  runSinglePredict();
}

async function runSinglePredict() {
  const ageDays = updateAgePreview();
  const payload = {
    animal_type: document.getElementById("animal_type").value,
    age_days: ageDays,
    intake_type: document.getElementById("intake_type").value,
    intake_condition: document.getElementById("intake_condition").value,
    sex_upon_intake: document.getElementById("sex_upon_intake").value,
    breed: document.getElementById("breed").value.trim() || "Unknown",
    color: document.getElementById("color").value.trim() || "Unknown",
    intake_month: Number(document.getElementById("intake_month").value),
    intake_weekday: document.getElementById("intake_weekday").value,
    intake_hour: Number(document.getElementById("intake_hour").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("hgb-score-big").textContent = fmtPct(data.hgb_prob);
  document.getElementById("logreg-score").textContent = fmtPct(data.logreg_prob);
  document.getElementById("species-age-rate").textContent = fmtPct(data.species_age_rate);
  document.getElementById("age-grp-name").textContent = data.age_group;
  document.getElementById("group-pct").textContent = `Top ${Math.max(1, Math.round((1 - data.group_percentile) * 100))}%`;

  const badge = document.getElementById("risk-tier-badge");
  badge.textContent = data.risk_tier;
  badge.className = `tier-badge tier-${data.tier_code}`;

  const clampPct = (p) => `${Math.min(100, Math.max(0, p * 100)).toFixed(1)}%`;
  document.getElementById("meter-fill").style.width = clampPct(data.hgb_prob);
  document.getElementById("marker-base").style.left = clampPct(data.base_rate);
  document.getElementById("marker-cv").style.left = clampPct(data.cv_oof_thresh);
  document.getElementById("marker-train").style.left = clampPct(data.train_thresh);
  document.getElementById("lbl-base").textContent = fmtPct(data.base_rate);
  document.getElementById("lbl-cv").textContent = fmtPct(data.cv_oof_thresh);
  document.getElementById("lbl-train").textContent = fmtPct(data.train_thresh);

  const recList = document.getElementById("recommendation-list");
  recList.innerHTML = data.recommendations.map((r) => `<li>${r}</li>`).join("");

  renderLocalImpactChart(data.feature_impacts.slice(0, 8));
}

function renderLocalImpactChart(impacts) {
  const ctx = document.getElementById("local-impact-chart");
  const labels = impacts.map((d) => `${d.label}: ${d.input_value}`);
  const vals = impacts.map((d) => d.delta_pp);
  const colors = vals.map((v) => (v >= 0 ? "rgba(220, 38, 38, 0.82)" : "rgba(15, 118, 110, 0.82)"));

  if (state.charts.localImpact) state.charts.localImpact.destroy();
  state.charts.localImpact = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: "Thay đổi xác suất (điểm %)",
        data: vals,
        backgroundColor: colors,
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          title: { display: true, text: "← Giảm nguy cơ | Tăng nguy cơ (điểm %) →" },
          grid: { color: "#eef2f6" },
        },
        y: { grid: { display: false } },
      },
    },
  });
}

async function runSimulation() {
  const quota = document.getElementById("sim-quota").value;
  const week = document.getElementById("sim-week").value;
  const liveOnly = document.getElementById("sim-live-only").checked;
  const selectedRule = state.selectedRule || "Global Model Score";
  document.getElementById("sim-quota-label").textContent = `${quota}%`;
  document.getElementById("sim-scope-note").textContent =
    `${week === "ALL" ? "38 tuần" : `Tuần ${week}`} · Top ${quota}%`;

  const res = await fetch(
    `/api/simulate?quota_pct=${quota}&week=${encodeURIComponent(week)}&live_only=${liveOnly}&selected_rule=${encodeURIComponent(selectedRule)}`
  );
  if (!res.ok) return;
  const sim = await res.json();
  state.selectedRule = sim.selected_rule;

  const kpiRow = document.getElementById("sim-kpi-row");
  kpiRow.innerHTML = sim.rules.map((r) => {
    const isSel = r.rule === sim.selected_rule;
    return `
      <div class="kpi-card ${isSel ? "kpi-highlight" : ""}" data-rule="${r.rule}" role="button" tabindex="0">
        <div class="kpi-head">
          <div class="kpi-title">${r.rule}</div>
          <span class="kpi-click-hint">${isSel ? "Đang xem" : "Nhấn để xem"}</span>
        </div>
        <div class="kpi-main mono">${r.detected_gt_30.toLocaleString()} <span style="font-size:0.85rem;font-weight:500;color:#5a6b7b">/ ${r.alerts.toLocaleString()} lượt chọn</span></div>
        <div class="kpi-meta">
          Precision: <strong class="mono">${r.precision_pct}%</strong> · Recall: <strong class="mono">${r.recall_pct}%</strong><br/>
          Recall (chó trưởng thành): <strong class="mono">${r.adult_dog_recall_pct}%</strong>${!sim.live_only ? ` · Cảnh báo trễ: <strong class="mono">${r.stale_alerts}</strong>` : ""}
        </div>
      </div>
    `;
  }).join("");

  kpiRow.querySelectorAll(".kpi-card").forEach((card) => {
    const activate = () => {
      state.selectedRule = card.dataset.rule;
      runSimulation();
    };
    card.addEventListener("click", activate);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });

  renderSimRulesChart(sim.rules, sim.selected_rule);
  renderSimWeeklyChart(sim.weekly_gain_series, sim.selected_rule);
  renderWeekDetailTable(sim);
}

function renderSimRulesChart(rules, selectedRule) {
  const ctx = document.getElementById("sim-rules-chart");
  if (state.charts.simRules) state.charts.simRules.destroy();
  state.charts.simRules = new Chart(ctx, {
    type: "bar",
    data: {
      labels: rules.map((r) => r.rule),
      datasets: [
        {
          label: "Phát hiện đúng (>30 ngày)",
          data: rules.map((r) => r.detected_gt_30),
          backgroundColor: rules.map((r) => (r.rule === selectedRule ? "#0f766e" : "rgba(15, 118, 110, 0.48)")),
          borderColor: rules.map((r) => (r.rule === selectedRule ? "#0b4f4a" : "transparent")),
          borderWidth: rules.map((r) => (r.rule === selectedRule ? 2 : 0)),
          borderRadius: 5,
        },
        {
          label: "Dương tính giả (≤30 ngày)",
          data: rules.map((r) => r.false_alerts),
          backgroundColor: "#cbd5e1",
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { stacked: true, grid: { display: false } },
        y: { stacked: true, title: { display: true, text: "Số lượng hồ sơ được chọn" } },
      },
    },
  });
}

function renderSimWeeklyChart(series, selectedRule) {
  const ctx = document.getElementById("sim-weekly-chart");
  const titleEl = document.getElementById("sim-weekly-title");
  const badgeEl = document.getElementById("sim-weekly-badge");
  if (state.charts.simWeekly) state.charts.simWeekly.destroy();

  if (selectedRule === "Global Model Score") {
    titleEl.textContent = "Chênh lệch số ca phát hiện theo tuần (Mô hình tổng quát − Quy tắc Loài × Tuổi)";
    badgeEl.textContent = "Số ca lưu trú >30 ngày phát hiện thêm mỗi tuần";
    const gains = series.map((d) => d.gain);
    state.charts.simWeekly = new Chart(ctx, {
      type: "bar",
      data: {
        labels: series.map((d) => d.week.slice(5)),
        datasets: [{
          label: "Chênh lệch ca >30 ngày (Mô hình − Loài×Tuổi)",
          data: gains,
          backgroundColor: gains.map((g) => (g >= 0 ? "rgba(15, 118, 110, 0.85)" : "rgba(220, 38, 38, 0.78)")),
          borderRadius: 3,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false } },
          y: { title: { display: true, text: "Chênh lệch số ca phát hiện / tuần" } },
        },
      },
    });
  } else {
    titleEl.textContent = `Số ca >30 ngày phát hiện theo tuần: ${selectedRule} so với Mô hình tổng quát`;
    badgeEl.textContent = "Đối chiếu hiệu quả từng tuần ở cùng hạn mức";
    state.charts.simWeekly = new Chart(ctx, {
      type: "line",
      data: {
        labels: series.map((d) => d.week.slice(5)),
        datasets: [
          {
            label: selectedRule,
            data: series.map((d) => d.selected_hits),
            borderColor: "#d97706",
            backgroundColor: "rgba(217, 119, 6, 0.14)",
            borderWidth: 2.2,
            tension: 0.2,
            pointRadius: 2.5,
          },
          {
            label: "Global Model Score",
            data: series.map((d) => d.global_hits),
            borderColor: "#0f766e",
            borderDash: [5, 4],
            borderWidth: 2,
            tension: 0.2,
            pointRadius: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { grid: { display: false } },
          y: { beginAtZero: true, title: { display: true, text: "Số ca >30 ngày phát hiện được" } },
        },
      },
    });
  }
}

function renderWeekDetailTable(sim) {
  const wrap = document.getElementById("week-detail-wrap");
  const titleEl = document.getElementById("week-detail-title");
  titleEl.textContent = `Phân bổ theo Loài × Nhóm tuổi & Danh sách hồ sơ — ${sim.selected_rule}`;

  const subgroupHtml = `
    <h3 class="detail-section-title">1. Phân bổ lượt chọn và độ phủ (Recall) theo Loài × Nhóm tuổi (${sim.selected_rule})</h3>
    <table>
      <thead>
        <tr>
          <th>Loài</th><th>Nhóm tuổi</th><th>Tổng hồ sơ</th><th>Số ca &gt;30 ngày</th>
          <th>Lượt được chọn</th><th>Tỷ trọng lượt chọn</th><th>Phát hiện đúng</th><th>Precision</th><th>Recall nhóm</th>
        </tr>
      </thead>
      <tbody>
        ${(sim.subgroup_breakdown || []).map((g) => `
          <tr class="${g.is_adult_dog ? "row-adult-dog" : ""}">
            <td><strong>${g.animal_type}</strong></td>
            <td>${g.age_group}${g.is_adult_dog ? ' <span class="tag tag-amber">Chó trưởng thành</span>' : ""}</td>
            <td class="mono">${g.total_cases.toLocaleString()}</td>
            <td class="mono">${g.positives_gt_30.toLocaleString()}</td>
            <td class="mono"><strong>${g.alerts_assigned.toLocaleString()}</strong></td>
            <td class="mono">${g.alert_share_pct}%</td>
            <td class="mono">${g.detected_gt_30.toLocaleString()}</td>
            <td class="mono">${g.precision_pct}%</td>
            <td class="mono"><strong>${g.recall_pct}%</strong></td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  const listTitle = sim.week === "ALL"
    ? `2. 25 hồ sơ tiêu biểu được chọn bởi ${sim.selected_rule} (trên toàn bộ 38 tuần)`
    : `2. Top 40 hồ sơ trong tuần ${sim.week} (ưu tiên các hồ sơ được chọn bởi ${sim.selected_rule})`;

  const rowsHtml = (sim.inspect_rows || []).map((r) => `
    <tr>
      <td class="mono">${r.animal_id}</td>
      <td>${r.animal_type} (${r.age_group})</td>
      <td>${r.intake_type} · ${r.intake_condition}</td>
      <td>${r.breed}</td>
      <td class="mono"><strong>${r.raw_score_pct}%</strong></td>
      <td class="mono">${r.age_rule_pct}%</td>
      <td>${r.flagged_selected ? `<span class="tag tag-green">Chọn (${sim.selected_rule === "Global Model Score" ? "Mô hình" : "Quy tắc này"})</span>` : '<span class="tag tag-slate">—</span>'}</td>
      <td>${r.flagged_global ? '<span class="tag tag-amber">Chọn (Global)</span>' : '<span class="tag tag-slate">—</span>'}</td>
      <td class="mono">${r.actual_days} ngày ${r.actual_gt_30 ? '<span class="tag tag-red">&gt;30d</span>' : '<span class="tag tag-slate">≤30d</span>'}</td>
      <td>${r.outcome_type}</td>
    </tr>
  `).join("");

  const recordsHtml = `
    <h3 class="detail-section-title">${listTitle}</h3>
    <table>
      <thead>
        <tr>
          <th>Animal ID</th><th>Loài / Tuổi</th><th>Tiếp nhận</th><th>Giống</th>
          <th>Xác suất Mô hình</th><th>Tỷ lệ Loài×Tuổi</th><th>${sim.selected_rule}</th><th>Global Model</th><th>Lưu trú thực tế</th><th>Kết cục</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  wrap.innerHTML = subgroupHtml + recordsHtml;
}

async function runBatchScoring(useSample = false) {
  const quota = document.getElementById("batch-quota").value;
  let fileObj = document.getElementById("batch-file").files[0];

  if (useSample) {
    const sampleRes = await fetch("/api/sample_csv");
    const csvText = await sampleRes.text();
    fileObj = new File([csvText], "aac_intake_batch_sample.csv", { type: "text/csv" });
  }
  if (!fileObj) {
    alert("Vui lòng chọn tệp CSV hoặc nhấn 'Dùng dữ liệu mẫu'.");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileObj);
  formData.append("quota_pct", quota);

  const res = await fetch("/api/batch_predict", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Không thể xử lý tệp CSV");
    return;
  }

  state.lastBatchRows = data.rows;
  const summaryEl = document.getElementById("batch-summary");
  summaryEl.classList.remove("hidden");
  summaryEl.innerHTML = `
    <div>
      Tệp <strong>${data.filename}</strong>: Đã xử lý <strong class="mono">${data.total_rows}</strong> hồ sơ ·
      Chọn ưu tiên Top <strong class="mono">${data.quota_pct}%</strong> (<strong class="mono">${data.flagged_count}</strong> hồ sơ) ·
      Ngưỡng kiểm định chéo (CV-OOF): <strong class="mono">${data.cv_oof_thresh_pct}%</strong>
    </div>
    <button type="button" class="btn btn-secondary" onclick="exportBatchCsv()">Tải xuống kết quả (CSV)</button>
  `;

  const wrap = document.getElementById("batch-table-wrap");
  wrap.classList.remove("hidden");
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Hạng</th><th>Animal ID</th><th>Loài</th><th>Tuổi (ngày)</th><th>Tiếp nhận</th><th>Tình trạng</th>
          <th>Giống</th><th>Xác suất HGB</th><th>LogReg</th><th>Phân loại</th>
        </tr>
      </thead>
      <tbody>
        ${data.rows.map((r) => `
          <tr>
            <td class="mono">#${r.rank}</td>
            <td class="mono">${r.animal_id}</td>
            <td>${r.animal_type}</td>
            <td class="mono">${r.age_days ?? "—"}</td>
            <td>${r.intake_type}</td>
            <td>${r.intake_condition}</td>
            <td>${r.breed}</td>
            <td class="mono"><strong>${r.hgb_prob_pct}%</strong></td>
            <td class="mono">${r.logreg_prob_pct}%</td>
            <td>${r.flagged_by_quota ? '<span class="tag tag-red">Ưu tiên kiểm tra</span>' : '<span class="tag tag-slate">Theo dõi thông thường</span>'}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

window.exportBatchCsv = function () {
  if (!state.lastBatchRows.length) return;
  const headers = Object.keys(state.lastBatchRows[0]);
  const lines = [headers.join(",")].concat(
    state.lastBatchRows.map((row) => headers.map((h) => `"${String(row[h] ?? "").replace(/"/g, '""')}"`).join(","))
  );
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "aac_triage_ranked_output.csv";
  a.click();
  URL.revokeObjectURL(url);
};

function renderEvidenceCharts(meta) {
  const prCtx = document.getElementById("pr-curve-chart");
  const palette = {
    "HistGradientBoosting": { color: "#0f766e", dash: [] },
    "Logistic Regression": { color: "#1d4ed8", dash: [] },
    "Dummy": { color: "#64748b", dash: [6, 4] },
  };
  const datasets = meta.unseen_metrics.map((m) => ({
    label: `${m.model} (AP ${m.ap.toFixed(3)})`,
    data: meta.pr_curves[m.model].map((pt) => ({ x: pt.recall * 100, y: pt.precision * 100 })),
    borderColor: palette[m.model].color,
    borderDash: palette[m.model].dash,
    borderWidth: 2.3,
    pointRadius: 0,
    fill: false,
    tension: 0.15,
  }));

  new Chart(prCtx, {
    type: "line",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: "linear", min: 0, max: 100, title: { display: true, text: "Recall (% ca >30 ngày phát hiện được)" } },
        y: { min: 0, max: 100, title: { display: true, text: "Precision (% cảnh báo chính xác)" } },
      },
    },
  });

  const permCtx = document.getElementById("perm-chart");
  const perms = meta.permutation_importance;
  new Chart(permCtx, {
    type: "bar",
    data: {
      labels: perms.map((p) => p.label),
      datasets: [{
        label: "Mức giảm AP khi hoán vị",
        data: perms.map((p) => p.mean_ap_drop),
        backgroundColor: "#1d4ed8",
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Mức giảm Average Precision (Unseen IDs)" } },
        y: { grid: { display: false } },
      },
    },
  });

  const leakWrap = document.getElementById("leakage-table-wrap");
  leakWrap.innerHTML = `
    <table>
      <thead>
        <tr><th>Nhóm biến bị loại trừ</th><th>Số cột</th><th>Các cột tiêu biểu</th><th>Lý do loại trừ để tránh rò rỉ dữ liệu</th></tr>
      </thead>
      <tbody>
        ${meta.excluded_leakage_groups.map((g) => `
          <tr>
            <td><strong>${g.category}</strong></td>
            <td class="mono">${g.count}</td>
            <td class="mono">${g.columns}</td>
            <td>${g.reason}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

async function bootstrap() {
  initTabs();
  const res = await fetch("/api/metadata");
  const meta = await res.json();
  state.meta = meta;

  const hgb = meta.unseen_metrics.find((m) => m.model === "HistGradientBoosting");
  document.getElementById("hdr-ap").textContent = hgb.ap.toFixed(3);
  document.getElementById("hdr-unseen").textContent = meta.summary.unseen_test_rows.toLocaleString();
  document.getElementById("hdr-base").textContent = fmtPct(meta.summary.unseen_positive_rate);

  populateSelect("intake_type", meta.vocab.intake_type);
  populateSelect("intake_condition", meta.vocab.intake_condition);
  populateSelect("sex_upon_intake", meta.vocab.sex_upon_intake);
  populateSelect("intake_weekday", meta.vocab.intake_weekday);
  populateSelect("intake_month", meta.vocab.intake_month, (m) => MONTH_NAMES[m - 1]);
  populateDatalist("breed-list", meta.vocab.breeds);
  populateDatalist("color-list", meta.vocab.colors);

  const simWeekSel = document.getElementById("sim-week");
  meta.weeks.forEach((w) => {
    const opt = document.createElement("option");
    opt.value = w;
    opt.textContent = `Tuần bắt đầu ${w}`;
    simWeekSel.appendChild(opt);
  });

  const presetBox = document.getElementById("preset-buttons");
  meta.presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-pill";
    btn.dataset.preset = p.id;
    btn.textContent = p.label;
    btn.title = p.description;
    btn.addEventListener("click", () => applyPreset(p));
    presetBox.appendChild(btn);
  });

  document.getElementById("age_value").addEventListener("input", updateAgePreview);
  document.getElementById("age_unit").addEventListener("change", updateAgePreview);
  document.getElementById("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSinglePredict();
  });

  document.getElementById("sim-quota").addEventListener("input", runSimulation);
  document.getElementById("sim-week").addEventListener("change", runSimulation);
  document.getElementById("sim-live-only").addEventListener("change", runSimulation);

  document.getElementById("batch-quota").addEventListener("input", (e) => {
    document.getElementById("batch-quota-label").textContent = `${e.target.value}%`;
  });
  document.getElementById("btn-upload-batch").addEventListener("click", () => runBatchScoring(false));
  document.getElementById("btn-run-sample-batch").addEventListener("click", () => runBatchScoring(true));

  renderEvidenceCharts(meta);
  applyPreset(meta.presets[0]);
  runSimulation();
}

document.addEventListener("DOMContentLoaded", bootstrap);
