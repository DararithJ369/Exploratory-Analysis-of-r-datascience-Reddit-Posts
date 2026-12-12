"use strict";

const state = {
  meta: null,
  posts: [],
  kpis: null,
  charts: null,
  selectedCategories: new Set(),
  q: "",
  sentiment: "",
  nmfTopic: "",
  bodyFilter: "all",
  minScore: 0,
  excludeOutliers: false,
  sortBy: "score",
  sortOrder: "desc",
  scatterScale: "log",
  scatterMetric: "cumulative",
  categoryMetric: "cumulative",
  circadianTz: "eastern",
  activeTab: "explorer",
  reportLoaded: false,
};

const CATEGORY_COLORS = {
  Career: "#0f4c5c",
  Salary: "#15803d",
  "AI/LLM": "#6d28d9",
  Learning: "#0369a1",
  Project: "#c2410c",
  Advice: "#991b1b",
  Other: "#64748b",
};

const PRESETS = {
  salary: {
    title: "Negotiating Senior Data Scientist Offer: Base Salary vs Equity",
    flair: "Career",
    body: "Received a total compensation package with base pay, annual bonus, and stock options. How should I benchmark this offer and negotiate better remuneration?",
  },
  agent: {
    title: "Open-source Python RAG Agent Framework using Transformers",
    flair: "Projects/Tooling",
    body: "Built a reproducible data pipeline and evaluation benchmark for LLM agents using scikit-learn embeddings and structured prompt templates on GitHub.",
  },
  career: {
    title: "Transitioning into Machine Learning Engineering with a Statistics Degree",
    flair: "Discussion",
    body: "Looking for advice on preparing for technical interviews, building an impactful capstone portfolio, and overcoming entry-level job screening challenges.",
  },
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function buildFilterParams() {
  const params = new URLSearchParams();
  if (state.q.trim()) params.set("q", state.q.trim());
  if (state.selectedCategories.size > 0) {
    params.set("category", Array.from(state.selectedCategories).join(","));
  }
  if (state.sentiment) params.set("sentiment", state.sentiment);
  if (state.nmfTopic) params.set("nmf_topic", state.nmfTopic);
  if (state.minScore > 0) params.set("min_score", String(state.minScore));
  if (state.excludeOutliers) params.set("exclude_outliers", "true");
  if (state.bodyFilter !== "all") params.set("body_filter", state.bodyFilter);
  params.set("sort_by", state.sortBy);
  params.set("order", state.sortOrder);
  return params;
}

function syncUrlState() {
  const params = buildFilterParams();
  if (state.activeTab !== "explorer") {
    params.set("tab", state.activeTab);
  }
  const qs = params.toString();
  const nextUrl = qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
  window.history.replaceState(null, "", nextUrl);
}

function hydrateStateFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const tab = params.get("tab");
  if (tab && ["explorer", "inspector", "analyzer", "report"].includes(tab)) {
    state.activeTab = tab;
  }
  if (params.has("q")) state.q = params.get("q") || "";
  if (params.has("category")) {
    (params.get("category") || "")
      .split(",")
      .map((c) => c.trim())
      .filter(Boolean)
      .forEach((c) => state.selectedCategories.add(c));
  }
  if (params.has("sentiment")) state.sentiment = params.get("sentiment") || "";
  if (params.has("nmf_topic")) state.nmfTopic = params.get("nmf_topic") || "";
  if (params.has("min_score")) state.minScore = Math.max(0, Number(params.get("min_score")) || 0);
  if (params.get("exclude_outliers") === "true") state.excludeOutliers = true;
  if (params.has("body_filter")) state.bodyFilter = params.get("body_filter") || "all";
  if (params.has("sort_by")) state.sortBy = params.get("sort_by") || "score";
  if (params.has("order")) state.sortOrder = params.get("order") === "asc" ? "asc" : "desc";
}

function applyStateToControls() {
  document.getElementById("filter-search").value = state.q;
  document.getElementById("filter-sentiment").value = state.sentiment;
  document.getElementById("filter-nmf").value = state.nmfTopic;
  document.getElementById("filter-body").value = state.bodyFilter;
  document.getElementById("filter-min-score").value = String(state.minScore);
  document.getElementById("min-score-val").textContent = String(state.minScore);
  document.getElementById("filter-exclude-outliers").checked = state.excludeOutliers;
  document.getElementById("sort-by-select").value = state.sortBy;
  document.getElementById("btn-sort-order").textContent = state.sortOrder === "desc" ? "DESC" : "ASC";

  document.querySelectorAll("#category-chips .chip-btn").forEach((btn) => {
    const cat = btn.getAttribute("data-category");
    btn.classList.toggle("active", state.selectedCategories.has(cat));
  });
}

function renderActiveFilterTags() {
  const bar = document.getElementById("active-filters-bar");
  const tags = [];

  if (state.q.trim()) {
    tags.push({ key: "q", val: "", label: `Query: "${state.q.trim()}"` });
  }
  state.selectedCategories.forEach((cat) => {
    tags.push({ key: "category", val: cat, label: `Category: ${cat}` });
  });
  if (state.sentiment) {
    tags.push({ key: "sentiment", val: "", label: `Sentiment: ${state.sentiment}` });
  }
  if (state.nmfTopic) {
    tags.push({ key: "nmfTopic", val: "", label: `Topic: ${state.nmfTopic}` });
  }
  if (state.bodyFilter !== "all") {
    tags.push({ key: "bodyFilter", val: "", label: `Type: ${state.bodyFilter}` });
  }
  if (state.minScore > 0) {
    tags.push({ key: "minScore", val: "", label: `Min Score >= ${state.minScore}` });
  }
  if (state.excludeOutliers) {
    tags.push({ key: "excludeOutliers", val: "", label: "Tukey Outliers Excluded" });
  }

  if (!tags.length) {
    bar.hidden = true;
    bar.innerHTML = "";
    return;
  }

  bar.hidden = false;
  bar.innerHTML =
    `<span class="field-label">Active:</span>` +
    tags
      .map(
        (t) =>
          `<button type="button" class="active-filter-tag" data-clear-key="${escapeHtml(t.key)}" data-clear-val="${escapeHtml(t.val)}">${escapeHtml(t.label)} x</button>`
      )
      .join("");

  bar.querySelectorAll(".active-filter-tag").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-clear-key");
      const val = btn.getAttribute("data-clear-val");
      if (key === "q") state.q = "";
      else if (key === "category") state.selectedCategories.delete(val);
      else if (key === "sentiment") state.sentiment = "";
      else if (key === "nmfTopic") state.nmfTopic = "";
      else if (key === "bodyFilter") state.bodyFilter = "all";
      else if (key === "minScore") state.minScore = 0;
      else if (key === "excludeOutliers") state.excludeOutliers = false;

      applyStateToControls();
      refreshFilteredData();
    });
  });
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const errData = await response.json();
      if (errData.detail) detail = errData.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

function formatPValue(p) {
  if (p === null || p === undefined) return "N/A";
  if (p < 0.001) return p.toExponential(2);
  return p.toFixed(3);
}

function renderKPIs(kpis) {
  if (!kpis) return;
  document.getElementById("kpi-n").textContent = kpis.n;
  document.getElementById("kpi-outliers").textContent = `Tukey outliers: ${kpis.outlier_count}`;
  document.getElementById("kpi-score").textContent =
    kpis.median_score !== null ? `${kpis.median_score} (IQR ${kpis.iqr_score})` : "--";
  document.getElementById("kpi-mean-score").textContent =
    kpis.mean_score !== null ? `Mean: ${kpis.mean_score}` : "Mean: --";
  document.getElementById("kpi-comments").textContent =
    kpis.median_comments !== null ? `${kpis.median_comments} (IQR ${kpis.iqr_comments})` : "--";
  document.getElementById("kpi-spearman").textContent =
    kpis.spearman_rho !== null ? `rho = ${kpis.spearman_rho.toFixed(3)}` : "N/A";
  document.getElementById("kpi-spearman-p").textContent = `p-value: ${formatPValue(kpis.spearman_p)}`;
  document.getElementById("kpi-kruskal").textContent =
    kpis.kruskal_score_h !== null ? `H = ${kpis.kruskal_score_h.toFixed(2)}` : "N/A";
  document.getElementById("kpi-kruskal-p").textContent = `p-value: ${formatPValue(kpis.kruskal_score_p)}`;
  document.getElementById("kpi-positive").textContent =
    kpis.positive_pct !== null ? `${kpis.positive_pct.toFixed(1)}%` : "--";
}

function renderFallbackNotice(containerId, message) {
  const el = document.getElementById(containerId);
  el.innerHTML = `<div class="chart-fallback">${escapeHtml(message)}</div>`;
}

function basePlotlyLayout(extra) {
  return Object.assign(
    {
      font: { family: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif', size: 12, color: "#141413" },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#faf9f6",
    },
    extra
  );
}

function renderAllCharts() {
  if (typeof window.Plotly === "undefined") {
    const msg = "Interactive Plotly library unavailable offline. Use Post Inspector or Figures & Report tab.";
    renderFallbackNotice("chart-scatter", msg);
    renderFallbackNotice("chart-category", msg);
    renderFallbackNotice("chart-circadian", msg);
    renderFallbackNotice("chart-sentiment", msg);
    return;
  }

  renderScatterChart();
  renderCategoryChart();
  renderCircadianChart();
  renderSentimentBoxChart();
}

function renderScatterChart() {
  const container = document.getElementById("chart-scatter");
  if (!state.posts.length) {
    window.Plotly.purge(container);
    renderFallbackNotice("chart-scatter", "No submissions match the active filters.");
    return;
  }
  container.innerHTML = "";

  const isLog = state.scatterScale === "log";
  const isVelocity = state.scatterMetric === "velocity";
  const grouped = {};

  for (const post of state.posts) {
    const cat = post.category || "Other";
    if (!grouped[cat]) grouped[cat] = [];
    grouped[cat].push(post);
  }

  const traces = Object.keys(grouped).map((cat) => {
    const rows = grouped[cat];
    const xVals = rows.map((r) => {
      const raw = isVelocity ? (r.score_per_day || 0) : (r.score || 0);
      return isLog ? Math.log1p(Math.max(raw, 0)) : raw;
    });
    const yVals = rows.map((r) => {
      const raw = isVelocity ? (r.comments_per_day || 0) : (r.comment_count || 0);
      return isLog ? Math.log1p(Math.max(raw, 0)) : raw;
    });
    return {
      name: `${cat} (${rows.length})`,
      type: "scatter",
      mode: "markers",
      x: xVals,
      y: yVals,
      customdata: rows.map((r) => r.post_id),
      text: rows.map(
        (r) =>
          `${r.post_title}<br>Score: ${r.score} | Comments: ${r.comment_count}<br>Sentiment: ${r.sentiment_compound}`
      ),
      hoverinfo: "text",
      marker: {
        size: 9,
        opacity: 0.85,
        color: CATEGORY_COLORS[cat] || "#64748b",
        line: { width: 1, color: "#ffffff" },
      },
    };
  });

  const xLabel = `${isLog ? "log1p(" : ""}${isVelocity ? "Score / Day" : "Score"}${isLog ? ")" : ""}`;
  const yLabel = `${isLog ? "log1p(" : ""}${isVelocity ? "Comments / Day" : "Comments"}${isLog ? ")" : ""}`;

  window.Plotly.newPlot(
    container,
    traces,
    basePlotlyLayout({
      margin: { t: 10, r: 16, b: 50, l: 54 },
      xaxis: { title: xLabel, zeroline: false, gridcolor: "#ebe8e0" },
      yaxis: { title: yLabel, zeroline: false, gridcolor: "#ebe8e0" },
      legend: { orientation: "h", y: -0.22 },
      hovermode: "closest",
    }),
    { responsive: true, displayModeBar: false }
  );

  container.on("plotly_click", (evt) => {
    if (evt && evt.points && evt.points.length > 0) {
      const postId = evt.points[0].customdata;
      const found = state.posts.find((p) => p.post_id === postId);
      if (found) openPostModal(found);
    }
  });
}

function renderCategoryChart() {
  const container = document.getElementById("chart-category");
  const rows = state.charts ? state.charts.by_category : [];
  if (!rows.length) {
    window.Plotly.purge(container);
    renderFallbackNotice("chart-category", "No category aggregations available for active filters.");
    return;
  }
  container.innerHTML = "";

  const isVelocity = state.categoryMetric === "velocity";
  const labels = rows.map((r) => `${r.category} (n=${r.count})`);
  const scoreVals = rows.map((r) => (isVelocity ? r.median_score_per_day : r.median_score));
  const commentVals = rows.map((r) => (isVelocity ? r.median_comments_per_day : r.median_comments));

  window.Plotly.newPlot(
    container,
    [
      {
        name: isVelocity ? "Median Score / Day" : "Median Score",
        type: "bar",
        x: labels,
        y: scoreVals,
        marker: { color: "#0f4c5c" },
      },
      {
        name: isVelocity ? "Median Comments / Day" : "Median Comments",
        type: "bar",
        x: labels,
        y: commentVals,
        marker: { color: "#c2410c" },
      },
    ],
    basePlotlyLayout({
      barmode: "group",
      margin: { t: 10, r: 16, b: 64, l: 52 },
      xaxis: { gridcolor: "#ebe8e0" },
      yaxis: { title: isVelocity ? "Median Daily Velocity" : "Median Cumulative Count", gridcolor: "#ebe8e0" },
      legend: { orientation: "h", y: -0.26 },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderCircadianChart() {
  const container = document.getElementById("chart-circadian");
  if (!state.charts || !state.posts.length) {
    window.Plotly.purge(container);
    renderFallbackNotice("chart-circadian", "No temporal records match the active filters.");
    return;
  }
  container.innerHTML = "";

  const zMatrix =
    state.circadianTz === "utc" ? state.charts.circadian_utc : state.charts.circadian_eastern;
  const xHours = Array.from({ length: 24 }, (_, h) => `${String(h).padStart(2, "0")}:00`);

  window.Plotly.newPlot(
    container,
    [
      {
        z: zMatrix,
        x: xHours,
        y: state.charts.day_labels,
        type: "heatmap",
        colorscale: [
          [0, "#faf9f6"],
          [0.25, "#cbe1e6"],
          [0.6, "#3b8294"],
          [1, "#0f4c5c"],
        ],
        hoverongaps: false,
      },
    ],
    basePlotlyLayout({
      margin: { t: 10, r: 16, b: 48, l: 88 },
      xaxis: { title: state.circadianTz === "utc" ? "Hour (UTC)" : "Hour (Eastern Time EDT/EST)" },
      yaxis: { autorange: "reversed" },
    }),
    { responsive: true, displayModeBar: false }
  );
}

function renderSentimentBoxChart() {
  const container = document.getElementById("chart-sentiment");
  if (!state.posts.length) {
    window.Plotly.purge(container);
    renderFallbackNotice("chart-sentiment", "No sentiment observations match the active filters.");
    return;
  }
  container.innerHTML = "";

  const grouped = {};
  for (const post of state.posts) {
    const cat = post.category || "Other";
    if (!grouped[cat]) grouped[cat] = [];
    if (post.sentiment_compound !== null && post.sentiment_compound !== undefined) {
      grouped[cat].push(post.sentiment_compound);
    }
  }

  const traces = Object.keys(grouped).map((cat) => ({
    name: cat,
    type: "box",
    y: grouped[cat],
    boxpoints: "outliers",
    marker: { color: CATEGORY_COLORS[cat] || "#64748b" },
  }));

  window.Plotly.newPlot(
    container,
    traces,
    basePlotlyLayout({
      margin: { t: 10, r: 16, b: 48, l: 54 },
      xaxis: { gridcolor: "#ebe8e0" },
      yaxis: { title: "VADER Compound Score", range: [-1.05, 1.05], gridcolor: "#ebe8e0" },
      showlegend: false,
    }),
    { responsive: true, displayModeBar: false }
  );
}

function sentimentBadgeClass(label) {
  if (label === "Positive") return "badge badge-positive";
  if (label === "Negative") return "badge badge-negative";
  return "badge badge-neutral";
}

function updateTableSortHeaders() {
  document.querySelectorAll("#posts-table th.sortable").forEach((th) => {
    const col = th.getAttribute("data-sort");
    if (col === state.sortBy) {
      th.setAttribute("aria-sort", state.sortOrder === "asc" ? "ascending" : "descending");
    } else {
      th.setAttribute("aria-sort", "none");
    }
  });
}

function renderInspectorTable() {
  const tbody = document.getElementById("posts-tbody");
  document.getElementById("inspector-count").textContent = state.posts.length;
  updateTableSortHeaders();

  if (!state.posts.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#716b63;padding:24px;">No submissions match the active filters.</td></tr>`;
    return;
  }

  const rowsHtml = state.posts
    .map((p) => {
      const dateShort = p.created_utc ? String(p.created_utc).slice(0, 10) : "--";
      const flairHtml = p.flair ? `<span class="flair-sub">Flair: ${escapeHtml(p.flair)}</span>` : "";
      const outlierTag =
        p.is_score_outlier || p.is_comment_outlier
          ? `<span class="flair-sub">Tukey 1.5x IQR Outlier</span>`
          : "";
      const sentScore = p.sentiment_compound !== null ? p.sentiment_compound.toFixed(3) : "--";
      return `
        <tr data-post-id="${escapeHtml(p.post_id)}">
          <td class="post-title-cell">${escapeHtml(p.post_title)}${flairHtml}${outlierTag}</td>
          <td><span class="badge">${escapeHtml(p.category)}</span></td>
          <td class="num">${p.score}</td>
          <td class="num">${p.comment_count}</td>
          <td class="num">${p.score_per_day !== null ? p.score_per_day.toFixed(1) : "--"}</td>
          <td class="num"><span class="${sentimentBadgeClass(p.sentiment_label)}">${sentScore}</span></td>
          <td>${escapeHtml(p.nmf_topic_name || "--")}</td>
          <td class="mono">${escapeHtml(dateShort)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.innerHTML = rowsHtml;

  tbody.querySelectorAll("tr[data-post-id]").forEach((rowEl) => {
    rowEl.addEventListener("click", () => {
      const postId = rowEl.getAttribute("data-post-id");
      const post = state.posts.find((item) => item.post_id === postId);
      if (post) openPostModal(post);
    });
  });
}

function attachLightDismissFallback(dialog) {
  if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    const isDialogContent =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!isDialogContent) dialog.close();
  });
}

function openPostModal(post) {
  const dialog = document.getElementById("post-modal");
  const badgesEl = document.getElementById("modal-badges");
  badgesEl.innerHTML = `
    <span class="badge">${escapeHtml(post.category)}</span>
    <span class="${sentimentBadgeClass(post.sentiment_label)}">${escapeHtml(post.sentiment_label)} (${post.sentiment_compound})</span>
    <span class="badge">${escapeHtml(post.nmf_topic_name || "Unassigned")}</span>
    ${post.is_score_outlier || post.is_comment_outlier ? '<span class="badge badge-negative">Tukey Outlier</span>' : ""}
  `;

  document.getElementById("modal-title").textContent = post.post_title || "Untitled";
  document.getElementById("modal-meta").textContent =
    `Author: u/${post.author || "unknown"} | UTC: ${post.created_utc || "--"} | Eastern (${post.tz_eastern_name || "EST"}): ${post.created_eastern || "--"}`;

  document.getElementById("modal-metrics").innerHTML = `
    <div class="metric-box"><span class="kpi-label">Score</span><strong class="mono">${post.score}</strong></div>
    <div class="metric-box"><span class="kpi-label">Comments</span><strong class="mono">${post.comment_count}</strong></div>
    <div class="metric-box"><span class="kpi-label">Score / Day</span><strong class="mono">${post.score_per_day !== null ? post.score_per_day.toFixed(2) : "--"}</strong></div>
    <div class="metric-box"><span class="kpi-label">NMF Confidence</span><strong class="mono">${post.nmf_confidence !== null ? (post.nmf_confidence * 100).toFixed(1) + "%" : "--"}</strong></div>
  `;

  document.getElementById("modal-body-text").textContent =
    post.body_clean && post.body_clean.trim()
      ? post.body_clean
      : "[No body text — title-only or external link submission preserved under zero-data-loss policy.]";

  const linkEl = document.getElementById("modal-reddit-link");
  if (post.url) {
    linkEl.href = post.url;
    linkEl.style.display = "inline-flex";
  } else {
    linkEl.style.display = "none";
  }

  if (typeof dialog.showModal === "function") {
    dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
}

function activateTab(target) {
  state.activeTab = target;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const isSelected = b.getAttribute("data-tab") === target;
    b.classList.toggle("active", isSelected);
    b.setAttribute("aria-selected", String(isSelected));
    b.setAttribute("tabindex", isSelected ? "0" : "-1");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.hidden = p.id !== `tab-${target}`;
  });
  document.getElementById("shared-filter-bar").hidden =
    target === "analyzer" || target === "report";
  syncUrlState();
  if (target === "explorer") {
    renderAllCharts();
  } else if (target === "report") {
    loadFiguresAndReport();
  }
}

async function refreshFilteredData() {
  const statusEl = document.getElementById("connection-status");
  statusEl.textContent = "Updating slice...";
  renderActiveFilterTags();
  syncUrlState();
  try {
    const params = buildFilterParams();
    const data = await fetchJson(`/api/posts?${params.toString()}`);
    state.posts = data.posts;
    state.kpis = data.kpis;
    state.charts = data.charts;
    renderKPIs(data.kpis);
    renderAllCharts();
    renderInspectorTable();
    statusEl.textContent = `${data.kpis.n} / ${state.meta ? state.meta.total_posts : data.kpis.n} posts`;
  } catch (err) {
    statusEl.textContent = `API error: ${err.message}`;
  }
}

async function loadMeta() {
  const meta = await fetchJson("/api/meta");
  state.meta = meta;

  const chipsContainer = document.getElementById("category-chips");
  chipsContainer.innerHTML = meta.categories
    .map(
      (cat) =>
        `<button type="button" class="chip-btn" data-category="${escapeHtml(cat)}">${escapeHtml(cat)}</button>`
    )
    .join("");

  chipsContainer.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.getAttribute("data-category");
      if (state.selectedCategories.has(cat)) {
        state.selectedCategories.delete(cat);
        btn.classList.remove("active");
      } else {
        state.selectedCategories.add(cat);
        btn.classList.add("active");
      }
      refreshFilteredData();
    });
  });

  const nmfSelect = document.getElementById("filter-nmf");
  meta.nmf_topics.forEach((topic) => {
    const opt = document.createElement("option");
    opt.value = topic;
    opt.textContent = topic;
    nmfSelect.appendChild(opt);
  });

  const slider = document.getElementById("filter-min-score");
  slider.max = String(Math.max(10, meta.score_range.max));

  if (meta.date_range && meta.date_range.min && meta.date_range.max) {
    const dMin = String(meta.date_range.min).slice(0, 10);
    const dMax = String(meta.date_range.max).slice(0, 10);
    document.getElementById("dataset-subtitle").textContent =
      `N = ${meta.total_posts} organic r/datascience posts (${dMin} to ${dMax}) with live non-parametric statistics and NLP inference.`;
  }
}

function renderMarkdownLite(mdText) {
  const lines = mdText.split(/\r?\n/);
  const out = [];
  let inTable = false;
  let inList = false;

  const inlineFmt = (str) =>
    escapeHtml(str)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inTable) { out.push("</tbody></table>"); inTable = false; }
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }

    if (line.startsWith("|") && line.endsWith("|")) {
      const cells = line.slice(1, -1).split("|").map((c) => c.trim());
      if (cells.every((c) => /^[:\- ]+$/.test(c))) {
        continue;
      }
      if (!inTable) {
        inTable = true;
        out.push("<table><thead><tr>" + cells.map((c) => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>");
      } else {
        out.push("<tr>" + cells.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>");
      }
      continue;
    }

    if (inTable) { out.push("</tbody></table>"); inTable = false; }

    if (line.startsWith("### ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${inlineFmt(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h2>${inlineFmt(line.slice(3))}</h2>`);
    } else if (line.startsWith("# ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h1>${inlineFmt(line.slice(2))}</h1>`);
    } else if (line.startsWith("- ")) {
      if (!inList) { inList = true; out.push("<ul>"); }
      out.push(`<li>${inlineFmt(line.slice(2))}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${inlineFmt(line)}</p>`);
    }
  }
  if (inTable) out.push("</tbody></table>");
  if (inList) out.push("</ul>");
  return out.join("\n");
}

async function loadFiguresAndReport() {
  if (state.reportLoaded) return;
  try {
    const [figRes, repRes] = await Promise.all([
      fetchJson("/api/figures"),
      fetchJson("/api/report"),
    ]);

    const grid = document.getElementById("figures-grid");
    grid.innerHTML = figRes.figures
      .map(
        (fig) => `
        <article class="figure-card">
          <h3>${escapeHtml(fig.title)}</h3>
          <img src="${escapeHtml(fig.url)}" alt="${escapeHtml(fig.title)}" data-title="${escapeHtml(fig.title)}" data-caption="${escapeHtml(fig.caption)}" loading="lazy" />
          <p class="chart-note">${escapeHtml(fig.caption)}</p>
        </article>
      `
      )
      .join("");

    grid.querySelectorAll("img").forEach((imgEl) => {
      imgEl.addEventListener("click", () => {
        const dialog = document.getElementById("image-modal");
        document.getElementById("image-modal-title").textContent = imgEl.getAttribute("data-title");
        document.getElementById("image-modal-img").src = imgEl.src;
        document.getElementById("image-modal-caption").textContent = imgEl.getAttribute("data-caption");
        if (typeof dialog.showModal === "function") {
          dialog.showModal();
        } else {
          dialog.setAttribute("open", "");
        }
      });
    });

    const reportBody = document.getElementById("statistical-report-body");
    reportBody.innerHTML = repRes.exists
      ? renderMarkdownLite(repRes.markdown)
      : "<p>Statistical report not yet generated. Run <code>make report</code> to generate it.</p>";

    state.reportLoaded = true;
  } catch (err) {
    document.getElementById("statistical-report-body").textContent = `Error loading report: ${err.message}`;
  }
}

function updateAnalyzerWordCount() {
  const title = document.getElementById("analyze-title").value.trim();
  const body = document.getElementById("analyze-body").value.trim();
  const combined = `${title} ${body}`.trim();
  const count = combined ? combined.split(/\s+/).length : 0;
  document.getElementById("analyze-word-count").textContent = `${count} ${count === 1 ? "word" : "words"}`;
}

async function handleAnalyzeSubmit(event) {
  event.preventDefault();
  const title = document.getElementById("analyze-title").value.trim();
  const flair = document.getElementById("analyze-flair").value.trim();
  const body = document.getElementById("analyze-body").value.trim();
  const errEl = document.getElementById("analyze-error");

  errEl.hidden = true;
  try {
    const res = await fetchJson("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, flair: flair || null, body }),
    });

    document.getElementById("analyze-placeholder").hidden = true;
    document.getElementById("analyze-output").hidden = false;

    document.getElementById("res-category").textContent = res.predicted_category;
    const bm = res.benchmark;
    document.getElementById("res-benchmark").textContent =
      bm.sample_size > 0
        ? `Historical n=${bm.sample_size} | Median Score: ${bm.median_score}, Comments: ${bm.median_comments}`
        : "No historical baseline in sample";

    document.getElementById("res-sentiment-label").textContent = res.sentiment.label;
    document.getElementById("res-sentiment-compound").textContent =
      `Compound: ${res.sentiment.compound.toFixed(4)} [-1.0 to +1.0]`;

    const pctPos = Math.max(0, Math.min(100, ((res.sentiment.compound + 1) / 2) * 100));
    document.getElementById("res-vader-scale").innerHTML = `
      <div class="polarity-scale" aria-label="VADER compound score position">
        <div class="polarity-marker" style="left:${pctPos.toFixed(1)}%"></div>
      </div>
      <div class="polarity-labels">
        <span>-1.0 Negative</span>
        <span>0.0 Neutral</span>
        <span>+1.0 Positive</span>
      </div>
    `;

    document.getElementById("res-vader-bars").innerHTML = [
      { label: "Positive Proportion", val: res.sentiment.pos, cls: "pos" },
      { label: "Neutral Proportion", val: res.sentiment.neu, cls: "neu" },
      { label: "Negative Proportion", val: res.sentiment.neg, cls: "neg" },
    ]
      .map(
        (item) => `
        <div class="bar-row">
          <span>${item.label}</span>
          <div class="bar-track"><div class="bar-fill ${item.cls}" style="width:${(item.val * 100).toFixed(1)}%"></div></div>
          <strong class="mono">${(item.val * 100).toFixed(1)}%</strong>
        </div>
      `
      )
      .join("");

    document.getElementById("res-nmf-primary").textContent =
      `${res.nmf_topic.name} (Share: ${(res.nmf_topic.share * 100).toFixed(1)}%)`;
    document.getElementById("res-nmf-keywords").textContent =
      res.nmf_topic.keywords.length
        ? `Top keywords: ${res.nmf_topic.keywords.join(", ")}`
        : "No domain keywords overlapped with fitted vocabulary.";

    document.getElementById("res-nmf-bars").innerHTML = res.nmf_distribution
      .map(
        (t) => `
        <div class="bar-row">
          <span title="${escapeHtml(t.name)}">${escapeHtml(t.name.slice(0, 26))}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(t.share * 100).toFixed(1)}%"></div></div>
          <strong class="mono">${(t.share * 100).toFixed(1)}%</strong>
        </div>
      `
      )
      .join("");

    const simList = document.getElementById("res-similar-list");
    if (!res.similar_posts.length) {
      simList.innerHTML = `<p class="chart-note">No historical vocabulary matches found.</p>`;
    } else {
      simList.innerHTML = res.similar_posts
        .map(
          (sp) => `
          <div class="similar-card" data-sim-id="${escapeHtml(sp.post_id)}">
            <div>
              <strong>${escapeHtml(sp.post_title)}</strong>
              <p class="chart-note">${escapeHtml(sp.category)} | Score: ${sp.score} | Comments: ${sp.comment_count}</p>
            </div>
            <span class="badge mono">${(sp.similarity * 100).toFixed(1)}% match</span>
          </div>
        `
        )
        .join("");

      simList.querySelectorAll(".similar-card").forEach((card) => {
        card.addEventListener("click", () => {
          const pid = card.getAttribute("data-sim-id");
          const match = state.posts.find((p) => p.post_id === pid);
          if (match) {
            openPostModal(match);
          } else {
            const sp = res.similar_posts.find((p) => p.post_id === pid);
            if (sp && sp.url) window.open(sp.url, "_blank", "noopener,noreferrer");
          }
        });
      });
    }
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  }
}

function wireControls() {
  const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.getAttribute("data-tab")));
    btn.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabButtons.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        tabButtons[nextIdx].focus();
        activateTab(tabButtons[nextIdx].getAttribute("data-tab"));
      }
    });
  });

  // Search debounce
  let debounceTimer = null;
  document.getElementById("filter-search").addEventListener("input", (e) => {
    state.q = e.target.value;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(refreshFilteredData, 220);
  });

  document.getElementById("filter-sentiment").addEventListener("change", (e) => {
    state.sentiment = e.target.value;
    refreshFilteredData();
  });

  document.getElementById("filter-nmf").addEventListener("change", (e) => {
    state.nmfTopic = e.target.value;
    refreshFilteredData();
  });

  document.getElementById("filter-body").addEventListener("change", (e) => {
    state.bodyFilter = e.target.value;
    refreshFilteredData();
  });

  const slider = document.getElementById("filter-min-score");
  slider.addEventListener("input", (e) => {
    state.minScore = Number(e.target.value);
    document.getElementById("min-score-val").textContent = String(state.minScore);
  });
  slider.addEventListener("change", refreshFilteredData);

  document.getElementById("filter-exclude-outliers").addEventListener("change", (e) => {
    state.excludeOutliers = e.target.checked;
    refreshFilteredData();
  });

  document.getElementById("btn-reset-filters").addEventListener("click", () => {
    state.q = "";
    state.selectedCategories.clear();
    state.sentiment = "";
    state.nmfTopic = "";
    state.bodyFilter = "all";
    state.minScore = 0;
    state.excludeOutliers = false;
    applyStateToControls();
    refreshFilteredData();
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const params = buildFilterParams();
    window.location.href = `/api/export?${params.toString()}`;
  });

  // Chart toggles
  document.querySelectorAll("[data-scatter-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scatterScale = btn.getAttribute("data-scatter-scale");
      document.querySelectorAll("[data-scatter-scale]").forEach((b) => b.classList.toggle("active", b === btn));
      renderScatterChart();
    });
  });

  document.querySelectorAll("[data-scatter-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scatterMetric = btn.getAttribute("data-scatter-metric");
      document.querySelectorAll("[data-scatter-metric]").forEach((b) => b.classList.toggle("active", b === btn));
      renderScatterChart();
    });
  });

  document.querySelectorAll("[data-cat-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.categoryMetric = btn.getAttribute("data-cat-metric");
      document.querySelectorAll("[data-cat-metric]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCategoryChart();
    });
  });

  document.querySelectorAll("[data-tz]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.circadianTz = btn.getAttribute("data-tz");
      document.querySelectorAll("[data-tz]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCircadianChart();
    });
  });

  // Table sorting
  document.getElementById("sort-by-select").addEventListener("change", (e) => {
    state.sortBy = e.target.value;
    refreshFilteredData();
  });

  document.getElementById("btn-sort-order").addEventListener("click", (e) => {
    state.sortOrder = state.sortOrder === "desc" ? "asc" : "desc";
    e.target.textContent = state.sortOrder === "desc" ? "DESC" : "ASC";
    refreshFilteredData();
  });

  document.querySelectorAll("#posts-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.getAttribute("data-sort");
      if (state.sortBy === col) {
        state.sortOrder = state.sortOrder === "desc" ? "asc" : "desc";
      } else {
        state.sortBy = col;
        state.sortOrder = "desc";
      }
      document.getElementById("sort-by-select").value = state.sortBy;
      document.getElementById("btn-sort-order").textContent = state.sortOrder === "desc" ? "DESC" : "ASC";
      refreshFilteredData();
    });
  });

  // Analyzer form, presets & word counter
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.getAttribute("data-preset")];
      if (!p) return;
      document.getElementById("analyze-title").value = p.title;
      document.getElementById("analyze-flair").value = p.flair;
      document.getElementById("analyze-body").value = p.body;
      updateAnalyzerWordCount();
    });
  });

  document.getElementById("analyze-title").addEventListener("input", updateAnalyzerWordCount);
  document.getElementById("analyze-body").addEventListener("input", updateAnalyzerWordCount);

  document.getElementById("btn-clear-analyze").addEventListener("click", () => {
    document.getElementById("analyze-title").value = "";
    document.getElementById("analyze-flair").value = "";
    document.getElementById("analyze-body").value = "";
    document.getElementById("analyze-error").hidden = true;
    document.getElementById("analyze-output").hidden = true;
    document.getElementById("analyze-placeholder").hidden = false;
    updateAnalyzerWordCount();
  });

  document.getElementById("analyze-form").addEventListener("submit", handleAnalyzeSubmit);

  // Native <dialog> light-dismiss fallback for browsers without closedby="any"
  attachLightDismissFallback(document.getElementById("post-modal"));
  attachLightDismissFallback(document.getElementById("image-modal"));
}

async function init() {
  hydrateStateFromUrl();
  wireControls();
  try {
    await loadMeta();
    applyStateToControls();
    activateTab(state.activeTab);
    await refreshFilteredData();
  } catch (err) {
    document.getElementById("connection-status").textContent = `Initialization failed: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", init);
