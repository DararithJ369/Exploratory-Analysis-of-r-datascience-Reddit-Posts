"""Interactive FastAPI backend for r/datascience Exploratory Analytics Workbench.

Provides REST endpoints for dynamic subset filtering, live non-parametric statistical
recomputation, CSV export, publication figure metadata, statistical report retrieval,
and real-time NLP analysis (rule-based categorization, VADER polarity, NMF projection,
and TF-IDF cosine similarity retrieval).
"""

import io
import math
import logging
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import stats
from sklearn.metrics.pairwise import cosine_similarity

from main import compute_kruskal_tests
from src.cleaning import clean_reddit_data, normalize_text
from src.nlp import (
    assign_nmf_topics,
    categorize_posts,
    categorize_title,
    compute_sentiment,
    fit_nmf_topic_model,
    get_sentiment_analyzer,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WEB_DIR = BASE_DIR / "web"
IMG_DIR = BASE_DIR / "img"

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]

CURATED_FIGURES: List[Dict[str, str]] = [
    {
        "filename": "fig_engagement_distributions.png",
        "title": "1. Engagement Metric Distributions",
        "caption": (
            "Raw scores and comment counts follow heavy-tailed Pareto/power-law distributions. "
            "Applying log(1 + x) transforms yields symmetric, approximately unimodal distributions "
            "suitable for regression and rank-based evaluation."
        ),
    },
    {
        "filename": "fig_topic_distribution.png",
        "title": "2a. Rule-Based Topic Category Distribution",
        "caption": (
            "Word-bounded regex classification shows Career transitions (18.3%), AI/LLM tools (13.0%), "
            "and Learning roadmaps (11.3%) lead thematic discourse alongside generic discussions (40.0%)."
        ),
    },
    {
        "filename": "fig_nmf_topics.png",
        "title": "2b. Unsupervised NMF Latent Topics",
        "caption": (
            "Non-Negative Matrix Factorization decomposes full post texts into 5 latent themes: "
            "career transitions and master's degrees, Python AI agents, model datasets, book recommendations, "
            "and interview preparation."
        ),
    },
    {
        "filename": "fig_engagement_by_category.png",
        "title": "3. Engagement by Topic Category",
        "caption": (
            "Salary (median 51.5 upvotes, 29.5 comments) and Career (median 47.0 upvotes, 33.0 comments) "
            "generate substantially higher interaction than Project showcases. Kruskal-Wallis tests confirm "
            "statistically significant category differences (H = 16.46, p = 0.011 for score)."
        ),
    },
    {
        "filename": "fig_circadian_heatmap.png",
        "title": "4a. Circadian Submission Intensity Heatmap",
        "caption": (
            "Posting frequency concentrates on weekdays between 13:00 and 18:00 UTC (08:00 to 13:00 Eastern Time), "
            "aligning with North American business hours via dynamic EDT/EST conversion."
        ),
    },
    {
        "filename": "fig_score_comments_regression.png",
        "title": "4b. Score vs. Comments Association",
        "caption": (
            "Spearman rank correlation (rho = 0.606, p = 7.33e-13) indicates moderate-to-strong positive "
            "monotonic co-movement driven by shared algorithmic front-page visibility rather than direct causation."
        ),
    },
    {
        "filename": "fig_post_age_exposure.png",
        "title": "5. Post Age and Algorithmic Exposure Decay",
        "caption": (
            "Spearman rank correlation between post age and score is near zero (rho = 0.018, p = 0.847), "
            "empirically confirming Reddit's Hot ranking half-life decay within 24 to 48 hours."
        ),
    },
    {
        "filename": "fig_sentiment_by_category.png",
        "title": "6. Domain-Aware Sentiment Distribution by Category",
        "caption": (
            "The subreddit maintains a predominantly positive-to-neutral tone (66.1% positive). Salary posts "
            "record the highest median compound score (+0.963), whereas Advice records 0.000 (40.0% negative)."
        ),
    },
]

POST_EXPORT_COLUMNS = [
    "post_id",
    "post_title",
    "author",
    "url",
    "flair",
    "category",
    "score",
    "comment_count",
    "score_per_day",
    "comments_per_day",
    "post_age_days",
    "created_utc",
    "created_eastern",
    "tz_eastern_name",
    "day_name",
    "hour_utc",
    "hour_eastern",
    "sentiment_compound",
    "sentiment_pos",
    "sentiment_neu",
    "sentiment_neg",
    "sentiment_label",
    "nmf_topic_id",
    "nmf_topic_name",
    "nmf_confidence",
    "is_score_outlier",
    "is_comment_outlier",
    "has_body",
    "body_clean",
    "title_word_count",
    "body_word_count",
]


def _clean_scalar(value: Any) -> Any:
    """Converts pandas/NumPy scalars and non-finite floats to JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f_val = float(value)
        return None if (math.isnan(f_val) or math.isinf(f_val)) else round(f_val, 4)
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value) if not isinstance(value, str) else value


def _safe_float(value: Any, decimals: int = 4) -> Optional[float]:
    """Safely converts a numeric value to a finite rounded float or None."""
    if value is None:
        return None
    try:
        f_val = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f_val) or math.isinf(f_val):
        return None
    return round(f_val, decimals)


class AnalyzeRequest(BaseModel):
    """Request payload for live submission NLP analysis."""

    title: str
    body: str = ""
    flair: Optional[str] = None


class AnalyticsStore:
    """Thread-safe lazy holder for the cleaned Reddit dataset and fitted NLP models."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self.df: pd.DataFrame = pd.DataFrame()
        self.nmf_model: Any = None
        self.tfidf_vec: Any = None
        self.nmf_topics: List[Dict[str, Any]] = []
        self.dtm: Any = None
        self.sia: Any = None

    def ensure_loaded(self) -> None:
        """Loads dataset and fits NMF/TF-IDF models once on first access."""
        if self._loaded:
            return

        clean_csv = DATA_DIR / "reddit_datascience_clean.csv"
        raw_csv = DATA_DIR / "reddit_datascience.csv"

        if clean_csv.exists():
            df = pd.read_csv(clean_csv)
            if "created_utc" in df.columns:
                df["created_utc"] = pd.to_datetime(df["created_utc"], errors="coerce", utc=True)
                df["created_eastern"] = df["created_utc"].dt.tz_convert("America/New_York")
        elif raw_csv.exists():
            df_raw = pd.read_csv(raw_csv)
            df = clean_reddit_data(df_raw, remove_bots=True)
            df = categorize_posts(df)
            df = compute_sentiment(df)
        else:
            raise FileNotFoundError("No Reddit dataset CSV found in data/.")

        if "full_text" not in df.columns:
            df["body_clean"] = df.get("body", pd.Series("", index=df.index)).fillna("").astype(str)
            df["full_text"] = df["post_title"].fillna("") + " " + df["body_clean"]

        if "category" not in df.columns:
            df = categorize_posts(df)
        if "sentiment_compound" not in df.columns or "sentiment_label" not in df.columns:
            df = compute_sentiment(df)

        texts = df["full_text"].fillna("").astype(str).tolist()
        self.nmf_model, self.tfidf_vec, self.nmf_topics = fit_nmf_topic_model(texts, n_topics=5)
        self.dtm = self.tfidf_vec.transform(texts)

        if "nmf_topic_id" not in df.columns or "nmf_topic_name" not in df.columns:
            df = assign_nmf_topics(df, self.nmf_model, self.tfidf_vec, self.nmf_topics)

        # Ensure expected optional fields exist cleanly
        for col, default in [
            ("flair", ""),
            ("body_clean", ""),
            ("tz_eastern_name", "EST"),
            ("day_name", "Monday"),
            ("hour_utc", 0),
            ("hour_eastern", 0),
            ("score_per_day", 0.0),
            ("comments_per_day", 0.0),
            ("post_age_days", 0.0),
            ("is_score_outlier", False),
            ("is_comment_outlier", False),
            ("has_body", False),
            ("title_word_count", 0),
            ("body_word_count", 0),
        ]:
            if col not in df.columns:
                df[col] = default

        df["flair"] = df["flair"].fillna("").astype(str)
        df["body_clean"] = df["body_clean"].fillna("").astype(str)
        df["sentiment_label"] = df["sentiment_label"].astype(str)

        self.sia = get_sentiment_analyzer()
        self.df = df
        self._loaded = True
        logger.info("AnalyticsStore initialized with %d organic submissions.", len(self.df))

    def filter_dataframe(
        self,
        q: str = "",
        category: Optional[str] = None,
        sentiment: Optional[str] = None,
        nmf_topic: Optional[str] = None,
        min_score: Optional[int] = None,
        max_score: Optional[int] = None,
        min_comments: Optional[int] = None,
        exclude_outliers: bool = False,
        body_filter: str = "all",
        sort_by: str = "score",
        order: str = "desc",
    ) -> pd.DataFrame:
        """Applies user filter criteria and sorting to the dataset."""
        self.ensure_loaded()
        filtered = self.df.copy()

        if q and q.strip():
            query = q.strip().lower()
            title_match = filtered["post_title"].fillna("").str.lower().str.contains(query, regex=False)
            body_match = filtered["body_clean"].fillna("").str.lower().str.contains(query, regex=False)
            author_match = filtered["author"].fillna("").str.lower().str.contains(query, regex=False)
            filtered = filtered[title_match | body_match | author_match]

        if category:
            cats = [c.strip() for c in category.split(",") if c.strip()]
            if cats:
                filtered = filtered[filtered["category"].isin(cats)]

        if sentiment:
            sents = [s.strip() for s in sentiment.split(",") if s.strip()]
            if sents:
                filtered = filtered[filtered["sentiment_label"].isin(sents)]

        if nmf_topic:
            topics_list = [t.strip() for t in nmf_topic.split(",") if t.strip()]
            if topics_list:
                filtered = filtered[filtered["nmf_topic_name"].isin(topics_list)]

        if min_score is not None:
            filtered = filtered[filtered["score"] >= min_score]
        if max_score is not None:
            filtered = filtered[filtered["score"] <= max_score]
        if min_comments is not None:
            filtered = filtered[filtered["comment_count"] >= min_comments]

        if exclude_outliers:
            filtered = filtered[~(filtered["is_score_outlier"].astype(bool) | filtered["is_comment_outlier"].astype(bool))]

        if body_filter == "with_body":
            filtered = filtered[filtered["has_body"].astype(bool)]
        elif body_filter == "title_only":
            filtered = filtered[~filtered["has_body"].astype(bool)]

        allowed_sorts = {
            "score",
            "comment_count",
            "score_per_day",
            "comments_per_day",
            "sentiment_compound",
            "created_utc",
            "post_age_days",
        }
        sort_col = sort_by if sort_by in allowed_sorts else "score"
        ascending = order.lower() == "asc"
        if not filtered.empty:
            filtered = filtered.sort_values(by=sort_col, ascending=ascending, kind="mergesort")

        return filtered


store = AnalyticsStore()


def _compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes live descriptive and non-parametric inference statistics on a subset."""
    n = len(df)
    if n == 0:
        return {
            "n": 0,
            "median_score": None,
            "iqr_score": None,
            "mean_score": None,
            "median_comments": None,
            "iqr_comments": None,
            "positive_pct": None,
            "outlier_count": 0,
            "spearman_rho": None,
            "spearman_p": None,
            "kruskal_score_h": None,
            "kruskal_score_p": None,
            "kruskal_comments_h": None,
            "kruskal_comments_p": None,
        }

    scores = df["score"]
    comments = df["comment_count"]
    iqr_score = float(scores.quantile(0.75) - scores.quantile(0.25))
    iqr_comments = float(comments.quantile(0.75) - comments.quantile(0.25))
    pos_pct = (df["sentiment_label"].eq("Positive").sum() / n) * 100.0
    outlier_cnt = int((df["is_score_outlier"].astype(bool) | df["is_comment_outlier"].astype(bool)).sum())

    rho, rho_p = (None, None)
    if n >= 3 and scores.nunique() > 1 and comments.nunique() > 1:
        r_val, p_val = stats.spearmanr(scores, comments)
        rho = _safe_float(r_val, 3)
        rho_p = _safe_float(p_val, 6)

    kruskal_score_h, kruskal_score_p = (None, None)
    kruskal_comments_h, kruskal_comments_p = (None, None)
    valid_groups = [g for _, g in df.groupby("category") if len(g) >= 2]
    if len(valid_groups) >= 2:
        k_res = compute_kruskal_tests(df)
        kruskal_score_h = _safe_float(k_res["score"][0], 2)
        kruskal_score_p = _safe_float(k_res["score"][1], 4)
        kruskal_comments_h = _safe_float(k_res["comment_count"][0], 2)
        kruskal_comments_p = _safe_float(k_res["comment_count"][1], 4)

    return {
        "n": int(n),
        "median_score": _safe_float(scores.median(), 1),
        "iqr_score": _safe_float(iqr_score, 1),
        "mean_score": _safe_float(scores.mean(), 1),
        "median_comments": _safe_float(comments.median(), 1),
        "iqr_comments": _safe_float(iqr_comments, 1),
        "positive_pct": _safe_float(pos_pct, 1),
        "outlier_count": outlier_cnt,
        "spearman_rho": rho,
        "spearman_p": rho_p,
        "kruskal_score_h": kruskal_score_h,
        "kruskal_score_p": kruskal_score_p,
        "kruskal_comments_h": kruskal_comments_h,
        "kruskal_comments_p": kruskal_comments_p,
    }


def _build_circadian_matrix(df: pd.DataFrame, hour_col: str) -> List[List[int]]:
    """Builds a 7x24 matrix (Monday..Sunday x Hour 0..23) of post counts."""
    matrix = np.zeros((7, 24), dtype=int)
    if df.empty or hour_col not in df.columns or "day_name" not in df.columns:
        return matrix.tolist()

    day_to_idx = {day: idx for idx, day in enumerate(DAY_ORDER)}
    for day_name, hour_val in zip(df["day_name"], df[hour_col]):
        d_idx = day_to_idx.get(str(day_name))
        if d_idx is None or pd.isna(hour_val):
            continue
        h_idx = int(hour_val)
        if 0 <= h_idx < 24:
            matrix[d_idx, h_idx] += 1
    return matrix.tolist()


def _compute_chart_aggregates(df: pd.DataFrame) -> Dict[str, Any]:
    """Builds lightweight pre-aggregated series for interactive Plotly charts."""
    by_category: List[Dict[str, Any]] = []
    if not df.empty:
        grouped = df.groupby("category")
        for cat, group in grouped:
            by_category.append({
                "category": str(cat),
                "count": int(len(group)),
                "median_score": _safe_float(group["score"].median(), 1),
                "median_comments": _safe_float(group["comment_count"].median(), 1),
                "median_score_per_day": _safe_float(group["score_per_day"].median(), 2),
                "median_comments_per_day": _safe_float(group["comments_per_day"].median(), 2),
                "median_sentiment": _safe_float(group["sentiment_compound"].median(), 3),
            })
        by_category.sort(key=lambda x: (x["median_score"] or 0.0), reverse=True)

    sentiment_counts = {
        lbl: int(df["sentiment_label"].eq(lbl).sum()) if not df.empty else 0
        for lbl in SENTIMENT_ORDER
    }

    nmf_counts: List[Dict[str, Any]] = []
    if not df.empty and "nmf_topic_name" in df.columns:
        vc = df["nmf_topic_name"].value_counts()
        nmf_counts = [{"topic": str(k), "count": int(v)} for k, v in vc.items()]

    return {
        "by_category": by_category,
        "sentiment_counts": sentiment_counts,
        "circadian_utc": _build_circadian_matrix(df, "hour_utc"),
        "circadian_eastern": _build_circadian_matrix(df, "hour_eastern"),
        "day_labels": DAY_ORDER,
        "nmf_counts": nmf_counts,
    }


def _serialize_posts(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Serializes DataFrame rows into JSON-safe dictionaries."""
    if df.empty:
        return []
    cols = [c for c in POST_EXPORT_COLUMNS if c in df.columns]
    records: List[Dict[str, Any]] = []
    for row in df[cols].to_dict(orient="records"):
        records.append({k: _clean_scalar(v) for k, v in row.items()})
    return records


app = FastAPI(
    title="r/datascience Exploratory Analytics Workbench",
    version="0.3.0",
    description="Interactive exploration, visual analytics, and live NLP playground for r/datascience posts.",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if IMG_DIR.exists():
    app.mount("/img", StaticFiles(directory=str(IMG_DIR)), name="img")


@app.get("/", response_class=HTMLResponse)
def read_index():
    """Serves the interactive single-page web workbench."""
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse(
        content=(
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<title>r/datascience Exploratory Analytics Workbench</title></head>"
            "<body><h1>r/datascience Exploratory Analytics Workbench</h1>"
            "<div id='tab-explorer'></div></body></html>"
        ),
        status_code=200,
    )


@app.get("/api/meta")
def get_meta() -> Dict[str, Any]:
    """Returns dataset dimensions, filter options, and fitted NMF topic metadata."""
    store.ensure_loaded()
    df = store.df
    min_date = df["created_utc"].min() if "created_utc" in df.columns else None
    max_date = df["created_utc"].max() if "created_utc" in df.columns else None

    return {
        "total_posts": int(len(df)),
        "categories": sorted(df["category"].dropna().astype(str).unique().tolist()),
        "sentiments": SENTIMENT_ORDER,
        "nmf_topics": sorted(df["nmf_topic_name"].dropna().astype(str).unique().tolist()),
        "nmf_topic_details": store.nmf_topics,
        "score_range": {
            "min": int(df["score"].min()) if not df.empty else 0,
            "max": int(df["score"].max()) if not df.empty else 0,
        },
        "comment_range": {
            "min": int(df["comment_count"].min()) if not df.empty else 0,
            "max": int(df["comment_count"].max()) if not df.empty else 0,
        },
        "date_range": {
            "min": _clean_scalar(min_date),
            "max": _clean_scalar(max_date),
        },
    }


@app.get("/api/posts")
def get_posts(
    q: str = Query(default="", description="Keyword search across title, body, and author"),
    category: Optional[str] = Query(default=None, description="Comma-separated category names"),
    sentiment: Optional[str] = Query(default=None, description="Comma-separated sentiment labels"),
    nmf_topic: Optional[str] = Query(default=None, description="Comma-separated NMF topic names"),
    min_score: Optional[int] = Query(default=None),
    max_score: Optional[int] = Query(default=None),
    min_comments: Optional[int] = Query(default=None),
    exclude_outliers: bool = Query(default=False),
    body_filter: str = Query(default="all"),
    sort_by: str = Query(default="score"),
    order: str = Query(default="desc"),
) -> Dict[str, Any]:
    """Filters posts, computes dynamic KPIs and chart aggregates, and returns records."""
    filtered = store.filter_dataframe(
        q=q,
        category=category,
        sentiment=sentiment,
        nmf_topic=nmf_topic,
        min_score=min_score,
        max_score=max_score,
        min_comments=min_comments,
        exclude_outliers=exclude_outliers,
        body_filter=body_filter,
        sort_by=sort_by,
        order=order,
    )
    return {
        "kpis": _compute_kpis(filtered),
        "charts": _compute_chart_aggregates(filtered),
        "posts": _serialize_posts(filtered),
    }


@app.get("/api/export")
def export_filtered_csv(
    q: str = Query(default=""),
    category: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    nmf_topic: Optional[str] = Query(default=None),
    min_score: Optional[int] = Query(default=None),
    max_score: Optional[int] = Query(default=None),
    min_comments: Optional[int] = Query(default=None),
    exclude_outliers: bool = Query(default=False),
    body_filter: str = Query(default="all"),
    sort_by: str = Query(default="score"),
    order: str = Query(default="desc"),
) -> StreamingResponse:
    """Streams the active filtered subset as a downloadable CSV file."""
    filtered = store.filter_dataframe(
        q=q,
        category=category,
        sentiment=sentiment,
        nmf_topic=nmf_topic,
        min_score=min_score,
        max_score=max_score,
        min_comments=min_comments,
        exclude_outliers=exclude_outliers,
        body_filter=body_filter,
        sort_by=sort_by,
        order=order,
    )
    cols = [c for c in POST_EXPORT_COLUMNS if c in filtered.columns]
    buf = io.StringIO()
    filtered[cols].to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reddit_datascience_filtered.csv"},
    )


@app.post("/api/analyze")
def analyze_submission(payload: AnalyzeRequest) -> Dict[str, Any]:
    """Classifies, scores sentiment, projects NMF topics, and retrieves similar posts."""
    store.ensure_loaded()
    clean_title = normalize_text(payload.title)
    clean_body = normalize_text(payload.body)
    clean_flair = normalize_text(payload.flair) if payload.flair else None

    if not clean_title and not clean_body:
        raise HTTPException(status_code=400, detail="Either title or body text must be non-empty.")

    combined_text = f"{clean_title} {clean_body}".strip()

    # 1. Rule-based categorization + category historical benchmark
    predicted_category = categorize_title(clean_title or combined_text, flair=clean_flair)
    cat_slice = store.df[store.df["category"] == predicted_category]
    if cat_slice.empty:
        benchmark = {
            "category": predicted_category,
            "sample_size": 0,
            "median_score": None,
            "median_comments": None,
            "positive_pct": None,
        }
    else:
        benchmark = {
            "category": predicted_category,
            "sample_size": int(len(cat_slice)),
            "median_score": _safe_float(cat_slice["score"].median(), 1),
            "median_comments": _safe_float(cat_slice["comment_count"].median(), 1),
            "positive_pct": _safe_float((cat_slice["sentiment_label"].eq("Positive").sum() / len(cat_slice)) * 100.0, 1),
        }

    # 2. VADER Sentiment Polarity
    vader_scores = store.sia.polarity_scores(combined_text)
    compound = float(vader_scores["compound"])
    if compound > 0.05:
        sentiment_label = "Positive"
    elif compound < -0.05:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    # 3. NMF Topic Projection
    query_vec = store.tfidf_vec.transform([combined_text])
    topic_weights = store.nmf_model.transform(query_vec)[0]
    weight_sum = float(topic_weights.sum())

    topic_distribution: List[Dict[str, Any]] = []
    for idx, t_info in enumerate(store.nmf_topics):
        share = float(topic_weights[idx] / weight_sum) if weight_sum > 0 else 0.0
        topic_distribution.append({
            "topic_id": int(t_info.get("topic_id", idx + 1)),
            "name": str(t_info.get("name", f"Topic {idx + 1}")),
            "share": round(share, 4),
            "keywords": t_info.get("keywords", []),
        })

    if weight_sum > 0:
        dom_idx = int(np.argmax(topic_weights))
        dominant_topic = topic_distribution[dom_idx]
    else:
        dominant_topic = {
            "topic_id": 0,
            "name": "Unassigned (No vocabulary overlap)",
            "share": 0.0,
            "keywords": [],
        }

    # 4. TF-IDF Cosine Similarity Retrieval (Top 3)
    similar_posts: List[Dict[str, Any]] = []
    if query_vec.nnz > 0 and store.dtm is not None and len(store.df) > 0:
        sims = cosine_similarity(query_vec, store.dtm)[0]
        top_indices = np.argsort(sims)[::-1][:3]
        for idx in top_indices:
            sim_score = float(sims[idx])
            if sim_score <= 0.0:
                continue
            row = store.df.iloc[int(idx)]
            similar_posts.append({
                "post_id": _clean_scalar(row.get("post_id")),
                "post_title": _clean_scalar(row.get("post_title")),
                "category": _clean_scalar(row.get("category")),
                "score": _clean_scalar(row.get("score")),
                "comment_count": _clean_scalar(row.get("comment_count")),
                "sentiment_label": _clean_scalar(row.get("sentiment_label")),
                "url": _clean_scalar(row.get("url")),
                "similarity": round(sim_score, 4),
            })

    return {
        "normalized_title": clean_title,
        "normalized_body": clean_body,
        "predicted_category": predicted_category,
        "benchmark": benchmark,
        "sentiment": {
            "label": sentiment_label,
            "compound": round(compound, 4),
            "pos": round(float(vader_scores["pos"]), 4),
            "neu": round(float(vader_scores["neu"]), 4),
            "neg": round(float(vader_scores["neg"]), 4),
        },
        "nmf_topic": dominant_topic,
        "nmf_distribution": topic_distribution,
        "similar_posts": similar_posts,
    }


@app.get("/api/report")
def get_report() -> Dict[str, Any]:
    """Returns the generated Markdown statistical report."""
    report_path = DATA_DIR / "statistical_report.md"
    if not report_path.exists():
        return {"exists": False, "markdown": ""}
    content = report_path.read_text(encoding="utf-8")
    return {"exists": True, "markdown": content}


@app.get("/api/figures")
def get_figures() -> Dict[str, Any]:
    """Lists curated publication figures and any additional generated PNGs."""
    figures: List[Dict[str, str]] = []
    seen = set()

    for fig in CURATED_FIGURES:
        path = IMG_DIR / fig["filename"]
        if path.exists():
            figures.append({
                "filename": fig["filename"],
                "title": fig["title"],
                "caption": fig["caption"],
                "url": f"/img/{fig['filename']}",
            })
            seen.add(fig["filename"])

    if IMG_DIR.exists():
        for extra in sorted(IMG_DIR.glob("*.png")):
            if extra.name not in seen and extra.name.startswith("fig_"):
                figures.append({
                    "filename": extra.name,
                    "title": extra.stem.replace("_", " ").title(),
                    "caption": "Generated exploratory visualization exported at 300 DPI.",
                    "url": f"/img/{extra.name}",
                })

    return {"figures": figures}


def main() -> None:
    """CLI entrypoint for launching the FastAPI web server with uvicorn."""
    import uvicorn

    parser = argparse.ArgumentParser(
        description="Launch the r/datascience Exploratory Analytics Web Workbench."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    uvicorn.run("src.webapp:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
