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
  Career: "#1d4ed8",
  Salary: "#15803d",
  "AI/LLM": "#7c3aed",
  Learning: "#0369a1",
  Project: "#b45309",
  Advice: "#be123c",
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
        opacity: 0.82,
        color: CATEGORY_COLORS[cat] || "#475569",
        line: { width: 1, color: "#ffffff" },
      },
    };
  });

  const xLabel = `${isLog ? "log1p(" : ""}${isVelocity ? "Score / Day" : "Score"}${isLog ? ")" : ""}`;
  const yLabel = `${isLog ? "log1p(" : ""}${isVelocity ? "Comments / Day" : "Comments"}${isLog ? ")" : ""}`;

  window.Plotly.newPlot(
    container,
    traces,
    {
      margin: { t: 10, r: 16, b: 48, l: 54 },
      xaxis: { title: xLabel, zeroline: false },
      yaxis: { title: yLabel, zeroline: false },
      legend: { orientation: "h", y: -0.22 },
      hovermode: "closest",
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#fafbfc",
    },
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
        marker: { color: "#1d4ed8" },
      },
      {
        name: isVelocity ? "Median Comments / Day" : "Median Comments",
        type: "bar",
        x: labels,
        y: commentVals,
        marker: { color: "#0f766e" },
      },
    ],
    {
      barmode: "group",
      margin: { t: 10, r: 16, b: 64, l: 52 },
      yaxis: { title: isVelocity ? "Median Daily Velocity" : "Median Cumulative Count" },
      legend: { orientation: "h", y: -0.26 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#fafbfc",
    },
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
        colorscale: "Blues",
        hoverongaps: false,
      },
    ],
    {
      margin: { t: 10, r: 16, b: 48, l: 88 },
      xaxis: { title: state.circadianTz === "utc" ? "Hour (UTC)" : "Hour (Eastern Time EDT/EST)" },
      yaxis: { autorange: "reversed" },
      paper_bgcolor: "rgba(0,0,0,0)",
    },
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
    marker: { color: CATEGORY_COLORS[cat] || "#475569" },
  }));

  window.Plotly.newPlot(
    container,
    traces,
    {
      margin: { t: 10, r: 16, b: 48, l: 54 },
      yaxis: { title: "VADER Compound Score", range: [-1.05, 1.05] },
      showlegend: false,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#fafbfc",
    },
    { responsive: true, displayModeBar: false }
  );
}

function sentimentBadgeClass(label) {
  if (label === "Positive") return "badge badge-positive";
  if (label === "Negative") return "badge badge-negative";
  return "badge badge-neutral";
}

function renderInspectorTable() {
  const tbody = document.getElementById("posts-tbody");
  document.getElementById("inspector-count").textContent = state.posts.length;

  if (!state.posts.length) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#68768a;padding:24px;">No submissions match the active filters.</td></tr>`;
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
          <td>${escapeHtml(dateShort)}</td>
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

function openPostModal(post) {
  const modal = document.getElementById("post-modal");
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
    <div class="metric-box"><span class="kpi-label">Score</span><strong>${post.score}</strong></div>
    <div class="metric-box"><span class="kpi-label">Comments</span><strong>${post.comment_count}</strong></div>
    <div class="metric-box"><span class="kpi-label">Score / Day</span><strong>${post.score_per_day !== null ? post.score_per_day.toFixed(2) : "--"}</strong></div>
    <div class="metric-box"><span class="kpi-label">NMF Confidence</span><strong>${post.nmf_confidence !== null ? (post.nmf_confidence * 100).toFixed(1) + "%" : "--"}</strong></div>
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

  modal.hidden = false;
}

async function refreshFilteredData() {
  const statusEl = document.getElementById("connection-status");
  statusEl.textContent = "Updating slice...";
  try {
    const params = buildFilterParams();
    const data = await fetchJson(`/api/posts?${params.toString()}`);
    state.posts = data.posts;
    state.kpis = data.kpis;
    state.charts = data.charts;
    renderKPIs(data.kpis);
    renderAllCharts();
    renderInspectorTable();
    statusEl.textContent = `Loaded ${data.kpis.n} of ${state.meta ? state.meta.total_posts : data.kpis.n} posts`;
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
          <img src="${escapeHtml(fig.url)}" alt="${escapeHtml(fig.title)}" data-title="${escapeHtml(fig.title)}" data-caption="${escapeHtml(fig.caption)}" />
          <p class="chart-note">${escapeHtml(fig.caption)}</p>
        </article>
      `
      )
      .join("");

    grid.querySelectorAll("img").forEach((imgEl) => {
      imgEl.addEventListener("click", () => {
        document.getElementById("image-modal-title").textContent = imgEl.getAttribute("data-title");
        document.getElementById("image-modal-img").src = imgEl.src;
        document.getElementById("image-modal-caption").textContent = imgEl.getAttribute("data-caption");
        document.getElementById("image-modal").hidden = false;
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
          <strong>${(item.val * 100).toFixed(1)}%</strong>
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
          <strong>${(t.share * 100).toFixed(1)}%</strong>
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
            <span class="badge">${(sp.similarity * 100).toFixed(1)}% match</span>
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
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      state.activeTab = target;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.hidden = p.id !== `tab-${target}`;
      });
      document.getElementById("shared-filter-bar").hidden =
        target === "analyzer" || target === "report";
      if (target === "explorer") {
        renderAllCharts();
      } else if (target === "report") {
        loadFiguresAndReport();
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

    document.getElementById("filter-search").value = "";
    document.getElementById("filter-sentiment").value = "";
    document.getElementById("filter-nmf").value = "";
    document.getElementById("filter-body").value = "all";
    document.getElementById("filter-min-score").value = "0";
    document.getElementById("min-score-val").textContent = "0";
    document.getElementById("filter-exclude-outliers").checked = false;
    document.querySelectorAll("#category-chips .chip-btn").forEach((b) => b.classList.remove("active"));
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
    e.target.textContent = state.sortOrder === "desc" ? "Desc" : "Asc";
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
      document.getElementById("btn-sort-order").textContent = state.sortOrder === "desc" ? "Desc" : "Asc";
      refreshFilteredData();
    });
  });

  // Analyzer form & presets
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.getAttribute("data-preset")];
      if (!p) return;
      document.getElementById("analyze-title").value = p.title;
      document.getElementById("analyze-flair").value = p.flair;
      document.getElementById("analyze-body").value = p.body;
    });
  });

  document.getElementById("analyze-form").addEventListener("submit", handleAnalyzeSubmit);

  // Modals
  document.getElementById("modal-close-btn").addEventListener("click", () => {
    document.getElementById("post-modal").hidden = true;
  });
  document.getElementById("post-modal").addEventListener("click", (e) => {
    if (e.target.id === "post-modal") e.target.hidden = true;
  });
  document.getElementById("image-modal-close").addEventListener("click", () => {
    document.getElementById("image-modal").hidden = true;
  });
  document.getElementById("image-modal").addEventListener("click", (e) => {
    if (e.target.id === "image-modal") e.target.hidden = true;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.getElementById("post-modal").hidden = true;
      document.getElementById("image-modal").hidden = true;
    }
  });
}

async function init() {
  wireControls();
  try {
    await loadMeta();
    await refreshFilteredData();
  } catch (err) {
    document.getElementById("connection-status").textContent = `Initialization failed: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", init);
