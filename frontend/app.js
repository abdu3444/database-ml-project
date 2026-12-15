/* Churn Risk Dashboard - vanilla JavaScript client (no libraries).
 * Talks to the Flask REST API over HTTP/JSON; every number shown here
 * is read from PostgreSQL through the API. */
"use strict";

const API = "/api";
const SEG_COLORS = { High: "#d64545", Medium: "#e09b2d", Low: "#2e9e6b" };
const PAGE_SIZE = 25;
const state = { offset: 0, total: 0 };

// ---------------------------------------------------------------- helpers
const $ = (sel) => document.querySelector(sel);
const pct = (v, d = 1) => (v == null ? "–" : (Number(v) * 100).toFixed(d) + "%");
const fmt = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, options) {
  const res = await fetch(API + path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (isError ? " error" : "");
  setTimeout(() => (t.className = "toast"), 2800);
}

function svg(tag, attrs = {}, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}

/** Horizontal bar chart drawn with SVG. items = [{label, value, color, text}] */
function barChart(container, items, { max, width = 560, barH = 22, labelW = 150, valueW = 70 } = {}) {
  const gap = 10;
  const h = items.length * (barH + gap) + 4;
  const top = max ?? Math.max(...items.map((i) => i.value), 0.0001);
  const root = svg("svg", { viewBox: `0 0 ${width} ${h}`, role: "img" });
  const plotW = width - labelW - valueW;
  items.forEach((it, i) => {
    const y = i * (barH + gap);
    root.appendChild(svg("text", { x: labelW - 8, y: y + barH / 2 + 4, "text-anchor": "end" }, it.label));
    root.appendChild(svg("rect", { x: labelW, y, width: plotW, height: barH, rx: 4, fill: "#eef1f6" }));
    const w = Math.max(2, (it.value / top) * plotW);
    const bar = svg("rect", { x: labelW, y, width: 0, height: barH, rx: 4, fill: it.color || "#2f5bea" });
    bar.appendChild(svg("title", {}, `${it.label}: ${it.text ?? it.value}`));
    root.appendChild(bar);
    requestAnimationFrame(() => {
      bar.style.transition = "width .5s ease";
      bar.setAttribute("width", w);
    });
    root.appendChild(svg("text", { x: labelW + w + 6, y: y + barH / 2 + 4, class: "val" }, it.text ?? it.value));
  });
  container.replaceChildren(root);
}

/** Grouped vertical bars: groups = [{label, values:[..]}], series = [{name,color}] */
function groupedBars(container, groups, series, { width = 900, height = 260 } = {}) {
  const pad = { l: 36, r: 10, t: 10, b: 30 };
  const plotW = width - pad.l - pad.r, plotH = height - pad.t - pad.b;
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + plotH - (g / 4) * plotH;
    root.appendChild(svg("line", { x1: pad.l, x2: width - pad.r, y1: y, y2: y, stroke: "#eef1f6" }));
    root.appendChild(svg("text", { x: pad.l - 6, y: y + 4, "text-anchor": "end" }, (g * 25) + "%"));
  }
  const groupW = plotW / groups.length;
  const barW = Math.min(28, (groupW - 20) / series.length);
  groups.forEach((grp, gi) => {
    const x0 = pad.l + gi * groupW + (groupW - barW * series.length) / 2;
    grp.values.forEach((v, si) => {
      const bh = v * plotH;
      const r = svg("rect", { x: x0 + si * barW, y: pad.t + plotH - bh, width: barW - 3, height: bh,
                              rx: 3, fill: series[si].color });
      r.appendChild(svg("title", {}, `${series[si].name} · ${grp.label}: ${pct(v)}`));
      root.appendChild(r);
    });
    root.appendChild(svg("text", { x: pad.l + gi * groupW + groupW / 2, y: height - 8,
                                   "text-anchor": "middle" }, grp.label));
  });
  const legend = document.createElement("div");
  legend.className = "legend";
  legend.innerHTML = series.map((s) => `<span style="--c:${s.color}">${esc(s.name)}</span>`).join("");
  container.replaceChildren(root, legend);
}

// ---------------------------------------------------------------- tabs
function showView(name) {
  const btn = document.querySelector(`.tab[data-view="${name}"]`);
  if (!btn) return;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".view").forEach((v) =>
    v.classList.toggle("active", v.id === "view-" + name));
  if (name === "customers") loadPredictions();
  if (name === "models") loadModels();
}
document.querySelectorAll(".tab").forEach((btn) =>
  btn.addEventListener("click", () => { history.replaceState(null, "", "#" + btn.dataset.view); showView(btn.dataset.view); }));

// ---------------------------------------------------------------- dashboard
async function loadDashboard() {
  const [s, segs, runs, bench] = await Promise.all([
    api("/summary"), api("/segments"), api("/model-runs"), api("/benchmark"),
  ]);
  if (!s.run_id) {
    $("#kpis").innerHTML = `<div class="kpi">No trained model yet – run <code>python ml/train.py</code>.</div>`;
    return;
  }
  const kpis = [
    ["Customers in DB", s.total_customers.toLocaleString(), `${s.scored.toLocaleString()} scored`],
    ["Actual churn rate", pct(s.actual_churned / s.total_customers), `${s.actual_churned} churned`],
    ["High-risk customers", s.high_risk.toLocaleString(), "probability ≥ 60%"],
    ["Active model", s.algorithm, `run #${s.run_id}`],
    ["F1-score", fmt(s.f1_score, 3), `recall ${pct(s.recall)} · threshold ${fmt(s.decision_threshold)}`],
    ["ROC-AUC", fmt(s.roc_auc, 3), `accuracy ${pct(s.accuracy)}`],
  ];
  $("#kpis").innerHTML = kpis.map(([l, v, n]) =>
    `<div class="kpi"><div class="label">${l}</div><div class="value">${esc(v)}</div><div class="note">${n}</div></div>`).join("");

  barChart($("#segment-chart"), segs.map((g) => ({
    label: `${g.risk_segment} risk`,
    value: g.customers,
    color: SEG_COLORS[g.risk_segment],
    text: `${g.customers} · actual churn ${pct(g.actual_churn_rate, 0)}`,
  })), { labelW: 90, valueW: 175 });
  if (s.cache) {
    const c = s.cache;
    $("#cache-info").innerHTML = `Served from materialized views
      (<code>mv_dashboard_summary</code>, <code>mv_segment_stats</code>) ·
      ${c.hit ? "cache hit" : "cache refreshed now"} · last refresh
      ${new Date(c.refreshed_at).toLocaleTimeString()} (${fmt(c.last_refresh_ms, 1)} ms, #${c.refresh_count})`;
  }

  const active = runs.find((r) => r.is_active);
  const [[tn, fp], [fn, tp]] = active.confusion_matrix;
  $("#confusion").innerHTML = `
    <div class="cm">
      <div></div><div class="h">Predicted: stay</div><div class="h">Predicted: churn</div>
      <div class="h">Actual: stay</div>
      <div class="cell good">${tn}<small>true negative</small></div>
      <div class="cell bad">${fp}<small>false positive</small></div>
      <div class="h">Actual: churn</div>
      <div class="cell bad">${fn}<small>false negative</small></div>
      <div class="cell good">${tp}<small>true positive</small></div>
    </div>
    <p class="hint">Test set: ${active.test_size} customers · decision threshold ${fmt(active.decision_threshold)}
      (tuned with 5-fold cross-validation)</p>`;

  const imp = (active.feature_importance || []).slice(0, 10);
  barChart($("#importance-chart"), imp.map((f) => ({
    label: f.feature.replace(/_/g, " "), value: f.importance, text: fmt(f.importance, 3),
  })), { labelW: 200 });

  if (bench.feature_extraction_ms) {
    const rows = [
      ["Feature extraction (all rows)", bench.feature_extraction_ms],
      ["Filtered aggregate", bench.filtered_aggregate_ms],
      ["Primary-key lookup", bench.pk_lookup_ms],
    ];
    $("#benchmark").innerHTML = `
      <table>
        <thead><tr><th>Query</th><th>Relational</th><th>JSONB doc</th></tr></thead>
        <tbody>${rows.map(([n, v]) => `<tr><td>${n}</td><td class="num">${fmt(v.relational)} ms</td>
              <td class="num">${fmt(v.document)} ms</td></tr>`).join("")}
          <tr><td>Storage size</td><td>${esc(bench.storage_size.relational)}</td><td>${esc(bench.storage_size.document)}</td></tr>
          <tr><td>Random Forest F1</td><td>${bench.model_f1_random_forest.relational}</td><td>${bench.model_f1_random_forest.document}</td></tr>
        </tbody>
      </table>
      ${bench.dashboard_cache ? `
      <h3 class="sub-h">Dashboard cache – live query vs materialized view</h3>
      <table>
        <thead><tr><th>Measure</th><th>Live</th><th>Cached</th></tr></thead>
        <tbody>
          <tr><td>KPI summary (server)</td><td class="num">${fmt(bench.dashboard_cache.summary_live_ms, 2)} ms</td>
              <td class="num">${fmt(bench.dashboard_cache.summary_cached_ms, 3)} ms</td></tr>
          <tr><td>Risk segments (server)</td><td class="num">${fmt(bench.dashboard_cache.segments_live_ms, 2)} ms</td>
              <td class="num">${fmt(bench.dashboard_cache.segments_cached_ms, 3)} ms</td></tr>
          <tr><td>Both, round trip from Python</td><td class="num">${fmt(bench.dashboard_cache.roundtrip_live_ms, 2)} ms</td>
              <td class="num">${fmt(bench.dashboard_cache.roundtrip_cached_ms, 2)} ms</td></tr>
          <tr><td>One cache refresh</td><td colspan="2" class="num">${fmt(bench.dashboard_cache.refresh_ms, 1)} ms</td></tr>
        </tbody>
      </table>` : ""}`;
  } else {
    $("#benchmark").innerHTML = `<p class="hint">Run <code>python ml/benchmark.py</code> to fill this panel.</p>`;
  }
}

// ---------------------------------------------------------------- customers
async function loadPredictions() {
  const params = new URLSearchParams({ limit: PAGE_SIZE, offset: state.offset });
  const q = $("#f-search").value.trim();
  if (q) params.set("q", q);
  if ($("#f-segment").value) params.set("segment", $("#f-segment").value);
  if ($("#f-contract").value) params.set("contract", $("#f-contract").value);

  try {
    const data = await api("/predictions?" + params);
    state.total = data.total;
    $("#pred-table tbody").innerHTML = data.rows.map((r) => `
      <tr data-id="${esc(r.customer_id)}">
        <td><strong>${esc(r.customer_id)}</strong></td>
        <td class="num"><span class="bar"><i style="width:${r.churn_probability * 100}%;background:${SEG_COLORS[r.risk_segment]}"></i></span>${pct(r.churn_probability)}</td>
        <td><span class="badge ${r.risk_segment}">${r.risk_segment}</span></td>
        <td>${esc(r.contract_type)}</td>
        <td class="num">${r.tenure_months} mo</td>
        <td class="num">$${fmt(r.monthly_charges)}</td>
        <td>${esc(r.internet_service)}</td>
        <td>${r.actual_churn == null ? "–" : r.actual_churn ? "Churned" : "Stayed"}</td>
        <td><span class="pill">${r.data_split}</span></td>
      </tr>`).join("") || `<tr><td colspan="9" class="hint">No customers match.</td></tr>`;
    const page = Math.floor(state.offset / PAGE_SIZE) + 1;
    const pages = Math.max(1, Math.ceil(state.total / PAGE_SIZE));
    $("#page-info").textContent = `Page ${page} / ${pages}`;
    $("#result-count").textContent = `${state.total.toLocaleString()} customers`;
    $("#prev").disabled = state.offset === 0;
    $("#next").disabled = state.offset + PAGE_SIZE >= state.total;
  } catch (e) {
    toast(e.message, true);
  }
}

let searchTimer;
$("#f-search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { state.offset = 0; loadPredictions(); }, 300);
});
["#f-segment", "#f-contract"].forEach((s) =>
  $(s).addEventListener("change", () => { state.offset = 0; loadPredictions(); }));
$("#prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - PAGE_SIZE); loadPredictions(); });
$("#next").addEventListener("click", () => { state.offset += PAGE_SIZE; loadPredictions(); });
$("#pred-table tbody").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-id]");
  if (tr) openCustomer(tr.dataset.id);
});

// ---------------------------------------------------------------- drawer
const yn = (v) => (v == null ? "n/a" : v ? "Yes" : "No");
async function openCustomer(id) {
  try {
    const { profile: p, predictions } = await api("/customers/" + encodeURIComponent(id));
    const latest = predictions[0];
    $("#drawer-body").innerHTML = `
      <h3>${esc(p.customer_id)}</h3>
      ${latest ? `<div class="gauge"><div class="big" style="color:${SEG_COLORS[latest.risk_segment]}">${pct(latest.churn_probability)}</div>
        <span class="badge ${latest.risk_segment}">${latest.risk_segment} risk</span></div>` : ""}
      <h4>Profile (v_customer_features)</h4>
      <dl class="kv">
        <dt>Gender</dt><dd>${esc(p.gender)}</dd>
        <dt>Senior / Partner / Dep.</dt><dd>${yn(p.senior_citizen)} / ${yn(p.partner)} / ${yn(p.dependents)}</dd>
        <dt>Tenure</dt><dd>${p.tenure_months} months</dd>
        <dt>Contract</dt><dd>${esc(p.contract_type)}</dd>
        <dt>Payment</dt><dd>${esc(p.payment_method)}</dd>
        <dt>Monthly / Total</dt><dd>$${fmt(p.monthly_charges)} / $${fmt(p.total_charges)}</dd>
        <dt>Internet</dt><dd>${esc(p.internet_service)}</dd>
        <dt>Tech support</dt><dd>${yn(p.tech_support)}</dd>
        <dt>Online security</dt><dd>${yn(p.online_security)}</dd>
        <dt>Actual churn</dt><dd>${p.churned == null ? "unknown (new customer)" : yn(p.churned)}</dd>
      </dl>
      <h4>Prediction history (predictions)</h4>
      <table><thead><tr><th>Run</th><th>Model</th><th>Prob.</th><th>Segment</th></tr></thead>
      <tbody>${predictions.map((h) => `<tr><td>#${h.run_id}</td><td>${esc(h.algorithm)}</td>
        <td class="num">${pct(h.churn_probability)}</td><td><span class="badge ${h.risk_segment}">${h.risk_segment}</span></td></tr>`).join("")}</tbody></table>`;
    $("#drawer").classList.add("open");
  } catch (e) {
    toast(e.message, true);
  }
}
$("#drawer-close").addEventListener("click", () => $("#drawer").classList.remove("open"));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#drawer").classList.remove("open"); });

// ---------------------------------------------------------------- predict
async function loadLookups() {
  const l = await api("/lookups");
  const opts = (arr) => arr.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
  $("#p-contract").innerHTML = opts(l.contract_types);
  $("#p-payment").innerHTML = opts(l.payment_methods);
  $("#p-internet").innerHTML = opts(l.internet_services);
  $("#p-internet").value = "Fiber optic";
  $("#p-payment").value = "Electronic check";
  $("#f-contract").innerHTML += opts(l.contract_types);
}

$("#predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  const body = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    body[el.name] = el.type === "checkbox" ? el.checked : el.value;
  }
  const btn = form.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const r = await api("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    $("#predict-result").innerHTML = `
      <h2>Result</h2>
      <div class="gauge">
        <div class="big" style="color:${SEG_COLORS[r.risk_segment]}">${pct(r.churn_probability)}</div>
        <span class="badge ${r.risk_segment}">${r.risk_segment} risk</span>
        <p>${r.predicted_churn ? "Customer is likely to churn" : "Customer is likely to stay"}</p>
      </div>
      <dl class="kv">
        <dt>New customer ID</dt><dd><a href="#" id="open-new">${esc(r.customer_id)}</a></dd>
        <dt>prediction_id</dt><dd>${r.prediction_id}</dd>
        <dt>Model</dt><dd>${esc(r.algorithm)} (run #${r.run_id})</dd>
        <dt>Decision threshold</dt><dd>${fmt(r.threshold)}</dd>
        <dt>Saved at</dt><dd>${new Date(r.predicted_at).toLocaleString()}</dd>
      </dl>
      <p class="hint">Rows written: customers, accounts, services, predictions.</p>`;
    $("#open-new").addEventListener("click", (ev) => { ev.preventDefault(); openCustomer(r.customer_id); });
    toast("Prediction saved to PostgreSQL");
    loadDashboard();
  } catch (err) {
    toast(err.message, true);
  } finally {
    btn.disabled = false;
  }
});

// ---------------------------------------------------------------- models
async function loadModels() {
  const runs = await api("/model-runs");
  $("#runs-table tbody").innerHTML = runs.map((r) => `
    <tr class="${r.is_active ? "active-run" : ""}">
      <td>#${r.run_id}${r.is_active ? " ★" : ""}</td><td>${esc(r.algorithm)}</td>
      <td class="num">${pct(r.accuracy)}</td><td class="num">${pct(r.precision_score)}</td>
      <td class="num">${pct(r.recall)}</td><td class="num">${fmt(r.f1_score, 3)}</td>
      <td class="num">${fmt(r.roc_auc, 3)}</td><td class="num">${fmt(r.decision_threshold)}</td>
      <td class="num">${fmt(r.fetch_time_ms, 0)} ms</td>
      <td class="num">${fmt(r.train_time_ms, 0)} ms</td>
      <td><span class="pill">${esc(r.training_reason)}</span></td>
      <td>${new Date(r.trained_at).toLocaleString()}</td>
    </tr>`).join("");

  // latest training batch = runs that share the newest trained_at and have CV scores
  const withCv = runs.filter((r) => r.cv_scores);
  const newest = withCv.length ? withCv[0].trained_at : null;
  const batch = withCv.filter((r) => r.trained_at === newest).reverse();
  $("#cv-table tbody").innerHTML = batch.map((r) => {
    const cv = r.cv_scores;
    return `<tr class="${r.is_active ? "active-run" : ""}">
      <td>${esc(r.algorithm)}${r.is_active ? " ★" : ""}</td>
      <td class="num">${fmt(cv.f1.mean, 3)} ± ${fmt(cv.f1.std, 3)}</td>
      <td class="folds">${cv.f1.per_fold.map((v) => fmt(v, 3)).join(" · ")}</td>
      <td class="num">${fmt(cv.roc_auc.mean, 3)}</td>
      <td class="num">${fmt(r.decision_threshold)}</td>
      <td class="num">${fmt(r.metrics_at_default?.f1, 3)}</td>
      <td class="num">${fmt(r.f1_score, 3)}</td></tr>`;
  }).join("") || `<tr><td colspan="7" class="hint">Run <code>python ml/train.py</code> to fill this table.</td></tr>`;

  const latest = {};
  runs.forEach((r) => { if (!latest[r.algorithm]) latest[r.algorithm] = r; });
  loadMonitoring();
  const algos = Object.values(latest);
  const palette = ["#2f5bea", "#2e9e6b", "#e09b2d", "#8a4fd6"];
  const metrics = [["Accuracy", "accuracy"], ["Precision", "precision_score"], ["Recall", "recall"],
                   ["F1", "f1_score"], ["ROC-AUC", "roc_auc"]];
  groupedBars($("#metric-chart"),
    metrics.map(([label, key]) => ({ label, values: algos.map((a) => Number(a[key])) })),
    algos.map((a, i) => ({ name: a.algorithm, color: palette[i % palette.length] })));
}

// ---------------------------------------------------------------- monitoring
const psiColor = (v) => (v >= 0.25 ? "#d64545" : v >= 0.1 ? "#e09b2d" : "#2e9e6b");

async function loadMonitoring() {
  const checks = await api("/monitoring");
  const last = checks[0];
  if (!last) {
    $("#monitor-latest").innerHTML = `<p class="hint">No health check yet – press <b>Run health check</b>
      or run <code>python ml/monitor.py</code>.</p>`;
    $("#psi-chart").innerHTML = "";
  } else {
    $("#monitor-latest").innerHTML = `
      <div class="monitor-summary">
        <span class="status ${last.status}">${last.status}</span>
        <div><b>Run #${last.run_id} ${esc(last.algorithm)}</b> · check #${last.check_id} ·
          ${new Date(last.checked_at).toLocaleString()}<br>
          <span class="hint">trained on ${last.reference_rows.toLocaleString()} customers ·
          ${last.current_rows} new since training · ${last.new_labels} new outcomes ·
          F1 on new customers ${last.current_f1 == null ? "–" : fmt(last.current_f1, 3)} ·
          model age ${fmt(last.model_age_days, 1)} days</span></div>
        <ul>${last.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      </div>`;
    const psi = Object.entries(last.psi || {});
    if (psi.length) {
      barChart($("#psi-chart"), psi.map(([k, v]) => ({
        label: k.replace(/_/g, " "), value: v, color: psiColor(v), text: fmt(v, 3),
      })), { labelW: 140, max: Math.max(0.3, ...psi.map(([, v]) => v)) });
    } else {
      $("#psi-chart").innerHTML = `<p class="hint">Not enough new customers for a drift test.</p>`;
    }
  }
  $("#monitor-table tbody").innerHTML = checks.map((c) => `
    <tr><td>#${c.check_id}</td><td>${new Date(c.checked_at).toLocaleString()}</td>
      <td>#${c.run_id}</td><td class="num">${c.current_rows}</td>
      <td class="num">${c.max_psi == null ? "–" : fmt(c.max_psi, 3)}</td>
      <td><span class="status ${c.status}">${c.status}</span></td>
      <td>${c.action === "retrained" ? `retrained → #${c.new_run_id}` :
            c.action === "kept_champion" ? "kept champion" : "–"}</td></tr>`).join("");
}

async function runJob(btn, path, done) {
  document.querySelectorAll("#monitoring-card .actions button").forEach((b) => (b.disabled = true));
  const label = btn.textContent;
  btn.textContent = "Running…";
  try {
    const r = await api(path, { method: "POST" });
    toast(done(r));
    await Promise.all([loadModels(), loadDashboard()]);
  } catch (e) {
    toast(e.message, true);
  } finally {
    btn.textContent = label;
    document.querySelectorAll("#monitoring-card .actions button").forEach((b) => (b.disabled = false));
  }
}
$("#btn-check").addEventListener("click", (e) =>
  runJob(e.target, "/monitoring/check", (r) => `Health check: ${r.status}`));
$("#btn-retrain").addEventListener("click", (e) =>
  runJob(e.target, "/retrain", (r) => (!r.retrained ? `Status ${r.status} – no retraining needed`
    : r.action === "retrained" ? `Retrained – new active model run #${r.decision.challenger_run_id}`
    : "Retrained – champion kept (challenger was not better)")));

// ---------------------------------------------------------------- init
(async function init() {
  try {
    await loadLookups();
    await loadDashboard();
    if (location.hash.length > 1) showView(location.hash.slice(1));
  } catch (e) {
    toast("API not reachable: " + e.message, true);
  }
})();
