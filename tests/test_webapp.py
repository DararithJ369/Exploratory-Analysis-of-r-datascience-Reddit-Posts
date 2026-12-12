"""Unit tests for the FastAPI interactive web backend (src.webapp)."""

import unittest
from fastapi.testclient import TestClient

from src.webapp import app


class TestWebAppAPI(unittest.TestCase):
    """Validates API endpoints, dynamic filtering, CSV streaming, and live NLP analysis."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_index_page_served(self) -> None:
        """Verifies GET / serves HTML with editorial workbench markup, tablist, and native dialogs."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/html", res.headers.get("content-type", ""))
        self.assertIn("Exploratory Analytics Workbench", res.text)
        self.assertIn("tab-explorer", res.text)
        self.assertIn('role="tablist"', res.text)
        self.assertIn('<dialog id="post-modal"', res.text)
        self.assertIn('closedby="any"', res.text)

    def test_meta_endpoint(self) -> None:
        """Verifies GET /api/meta returns expected metadata and topic definitions."""
        res = self.client.get("/api/meta")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreater(data["total_posts"], 0)
        self.assertIn("Career", data["categories"])
        self.assertEqual(len(data["sentiments"]), 3)
        self.assertEqual(len(data["nmf_topics"]), 5)
        self.assertEqual(len(data["nmf_topic_details"]), 5)
        self.assertIn("score_range", data)
        self.assertIn("comment_range", data)

    def test_posts_filtering_and_kpis(self) -> None:
        """Verifies dynamic subset filtering and non-parametric KPI computation."""
        # Unfiltered baseline
        res_all = self.client.get("/api/posts")
        self.assertEqual(res_all.status_code, 200)
        payload_all = res_all.json()
        self.assertGreater(payload_all["kpis"]["n"], 0)
        self.assertIsNotNone(payload_all["kpis"]["spearman_rho"])
        self.assertIsNotNone(payload_all["kpis"]["kruskal_score_h"])

        # Multi-category filter
        res_cat = self.client.get("/api/posts", params={"category": "Career,Salary"})
        self.assertEqual(res_cat.status_code, 200)
        payload_cat = res_cat.json()
        self.assertGreater(payload_cat["kpis"]["n"], 0)
        self.assertLess(payload_cat["kpis"]["n"], payload_all["kpis"]["n"])
        for post in payload_cat["posts"]:
            self.assertIn(post["category"], ["Career", "Salary"])

        # Sentiment + outlier exclusion + keyword + min_score
        res_sent = self.client.get("/api/posts", params={"sentiment": "Positive", "exclude_outliers": "true"})
        self.assertEqual(res_sent.status_code, 200)
        for post in res_sent.json()["posts"]:
            self.assertEqual(post["sentiment_label"], "Positive")
            self.assertFalse(post["is_score_outlier"])
            self.assertFalse(post["is_comment_outlier"])

        res_kw = self.client.get("/api/posts", params={"q": "salary", "min_score": 50})
        self.assertEqual(res_kw.status_code, 200)
        for post in res_kw.json()["posts"]:
            self.assertGreaterEqual(post["score"], 50)

    def test_posts_empty_filter_result(self) -> None:
        """Verifies empty filter subsets return 200 cleanly with null correlation metrics."""
        res = self.client.get("/api/posts", params={"min_score": 999999})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["kpis"]["n"], 0)
        self.assertIsNone(data["kpis"]["spearman_rho"])
        self.assertIsNone(data["kpis"]["kruskal_score_h"])
        self.assertEqual(data["posts"], [])

    def test_export_csv(self) -> None:
        """Verifies filtered CSV download endpoint streams valid CSV records."""
        res = self.client.get("/api/export", params={"category": "Salary"})
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/csv", res.headers.get("content-type", ""))
        lines = [line for line in res.text.strip().splitlines() if line.strip()]
        self.assertGreater(len(lines), 1)
        self.assertIn("post_id", lines[0])
        self.assertIn("Salary", lines[1])

    def test_analyze_endpoint(self) -> None:
        """Verifies live NLP post analyzer classifies text, scores sentiment, and finds similar posts."""
        res = self.client.post(
            "/api/analyze",
            json={
                "title": "Negotiating a Senior Data Scientist Salary Offer and Total Comp",
                "body": "Looking for benchmark advice on base pay, equity stock options, and annual bonus.",
                "flair": "Career",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn(data["predicted_category"], ["Career", "Salary", "AI/LLM", "Project", "Learning", "Advice", "Other"])
        self.assertIn(data["sentiment"]["label"], ["Positive", "Neutral", "Negative"])
        self.assertIn("nmf_topic", data)
        self.assertEqual(len(data["nmf_distribution"]), 5)
        self.assertIn("benchmark", data)
        self.assertLessEqual(len(data["similar_posts"]), 3)
        self.assertGreater(len(data["similar_posts"]), 0)

        # Empty input must return 400
        res_empty = self.client.post("/api/analyze", json={"title": "   ", "body": ""})
        self.assertEqual(res_empty.status_code, 400)

    def test_figures_and_report_endpoints(self) -> None:
        """Verifies publication figures and markdown statistical report endpoints."""
        res_figs = self.client.get("/api/figures")
        self.assertEqual(res_figs.status_code, 200)
        figs = res_figs.json()["figures"]
        self.assertGreaterEqual(len(figs), 6)
        self.assertTrue(all("url" in f and "title" in f for f in figs))

        res_rep = self.client.get("/api/report")
        self.assertEqual(res_rep.status_code, 200)
        rep = res_rep.json()
        self.assertTrue(rep["exists"])
        self.assertIn("Statistical", rep["markdown"])


if __name__ == "__main__":
    unittest.main()
