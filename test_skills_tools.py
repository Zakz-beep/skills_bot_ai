"""Unit tests for Hyperliquid, SQLite DB, Yahoo Finance, and Macro CLI tools."""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))

import cron_briefing_cli
import cross_asset_graph_cli
import db_cli
import hyperliquid_cli
import kalman_orb_cli
import macro_cli
import param_lab_cli
import yfinance_cli


class TestSkillsTools(unittest.TestCase):
    def test_sqlite_db_inspector_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "sample.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, sym TEXT, px REAL)")
            conn.executemany(
                "INSERT INTO trades (sym, px) VALUES (?, ?)",
                [("SPY", 500.5), ("QQQ", 430.0), ("NVDA", 125.25)],
            )
            conn.commit()
            conn.close()

            listed = db_cli.list_dbs(tmp)
            self.assertEqual(listed["count"], 1)

            schema = db_cli.inspect_schema(db_path)
            self.assertEqual(schema["tables"][0]["rows"], 3)

            prof = db_cli.profile_table(db_path, "trades", sample=2)
            self.assertEqual(prof["total_rows"], 3)
            self.assertEqual(len(prof["sample"]), 2)

            q = db_cli.run_query(db_path, "SELECT sym, px FROM trades ORDER BY px DESC", limit=2)
            self.assertEqual(q["row_count"], 2)
            self.assertTrue(q["truncated"])

            with self.assertRaises(ValueError):
                db_cli.run_query(db_path, "DELETE FROM trades")

    def test_hyperliquid_cli_mocked(self) -> None:
        mock_candles = [
            {"t": 1700000000000 + i * 3600000, "o": "100", "h": "102", "l": "99", "c": str(100 + i), "v": "50"}
            for i in range(10)
        ]
        with patch.object(hyperliquid_cli, "_post", return_value=mock_candles):
            res = hyperliquid_cli.fetch_candles("BTC", interval="1h", limit=10, tail=3)
            self.assertEqual(res["count"], 10)
            self.assertEqual(len(res["candles_tail"]), 3)
            self.assertIsNotNone(res["summary"]["rv_annualized_pct"])

        mock_meta = (
            {"universe": [{"name": "BTC"}, {"name": "xyz:TSLA"}]},
            [
                {"markPx": "95000", "prevDayPx": "94000", "funding": "0.0001", "openInterest": "1000", "dayNtlVlm": "500000000"},
                {"markPx": "350", "prevDayPx": "345", "funding": "-0.00005", "openInterest": "2000", "dayNtlVlm": "10000000"},
            ],
        )
        with patch.object(hyperliquid_cli, "_post", return_value=mock_meta):
            mkts = hyperliquid_cli.fetch_markets(top=5)
            self.assertEqual(mkts["top_markets"][0]["coin"], "BTC")
            self.assertEqual(mkts["top_markets"][1]["coin"], "xyz:TSLA")

    def test_yfinance_and_macro_mocked(self) -> None:
        mock_chart = {
            "meta": {"symbol": "SPY", "currency": "USD", "exchangeName": "PCX", "regularMarketPrice": 510.0, "chartPreviousClose": 505.0},
            "timestamp": [1700000000 + i * 86400 for i in range(25)],
            "indicators": {
                "quote": [
                    {
                        "open": [500.0 + i * 0.3 for i in range(25)],
                        "high": [502.0 + i * 0.3 for i in range(25)],
                        "low": [499.0 + i * 0.3 for i in range(25)],
                        "close": [501.0 + i * 0.3 for i in range(25)],
                        "volume": [1000000] * 25,
                    }
                ]
            },
        }
        with patch.object(yfinance_cli, "_fetch_chart", return_value=mock_chart):
            ohlcv = yfinance_cli.fetch_ohlcv("SPY", tail=5)
            self.assertEqual(len(ohlcv["bars_tail"]), 5)
            self.assertIsNotNone(ohlcv["summary"]["rv_20_ann_pct"])

            macro = macro_cli.fetch_macro_snapshot()
            self.assertEqual(len(macro["assets"]), len(macro_cli.MACRO_BASKET))

    def test_kalman_orb_and_cron_briefing(self) -> None:
        # Synthetic NY 5m session bars (09:30 to 10:30 NY = 14:30 to 15:30 UTC in winter)
        bars = [
            {"t": f"2026-12-02T14:{30 + i * 5:02d}Z", "o": 500 + i * 0.2, "h": 501 + i * 0.3, "l": 499.5, "c": 500.5 + i * 0.4, "v": 1000}
            for i in range(6)
        ] + [
            {"t": f"2026-12-02T15:{i * 5:02d}Z", "o": 503.0 + i * 0.5, "h": 504.0 + i * 0.5, "l": 502.5, "c": 503.5 + i * 0.5, "v": 1200}
            for i in range(6)
        ]
        with patch.object(yfinance_cli, "fetch_ohlcv", return_value={"bars_tail": bars}):
            res = kalman_orb_cli.analyze_kalman_orb("SPY", source="yahoo", interval="5m", orb_minutes=15)
            self.assertEqual(res["orb"]["breakout_state"], "above_orb_high")
            self.assertEqual(res["confluence"], "bullish_orb_with_kalman_trend")
            self.assertGreater(res["kalman"]["kf_slope_per_bar"], 0.0)

        with (
            patch.object(macro_cli, "fetch_macro_snapshot", return_value={"regime": {"vix": 16.5}}),
            patch.object(cross_asset_graph_cli, "build_knowledge_graph", return_value={"anomalies": {"regime_shifts": [], "hidden_nonlinear_links": []}, "edges": []}),
            patch.object(hyperliquid_cli, "fetch_markets", return_value={"top_markets": [{"coin": "BTC"}]}),
            patch.object(kalman_orb_cli, "analyze_kalman_orb", return_value=res),
        ):
            brief = cron_briefing_cli.build_briefing(orb_symbols=["SPY"], include_options=False)
            self.assertEqual(brief["macro"]["vix"], 16.5)
            self.assertIn("SPY", brief["kalman_orb"])
            self.assertIn("graph_intel", brief)

    def test_cross_asset_graph_linear_and_nonlinear(self) -> None:
        import numpy as np

        rng = np.random.default_rng(42)
        n = 110
        dates = [f"2026-01-{(i % 28) + 1:02d}_{i:03d}" for i in range(n)]
        r_spy = rng.normal(0.0005, 0.01, size=n - 1)
        # QQQ: linear positive to SPY; VIX: inverse linear; NL: pure non-linear quadratic (r^2)
        r_qqq = 1.2 * r_spy + rng.normal(0.0, 0.003, size=n - 1)
        r_vix = -4.0 * r_spy + rng.normal(0.0, 0.01, size=n - 1)
        r_nl = 8.0 * (r_spy ** 2 - np.mean(r_spy ** 2)) + rng.normal(0.0, 0.0002, size=n - 1)

        def _to_px(r):
            px = [100.0]
            for rv in r:
                px.append(px[-1] * float(np.exp(rv)))
            return dict(zip(dates, px))

        series_map = {"SPY": _to_px(r_spy), "QQQ": _to_px(r_qqq), "^VIX": _to_px(r_vix), "NL": _to_px(r_nl)}
        graph = cross_asset_graph_cli.build_knowledge_graph(
            ["SPY", "QQQ", "^VIX", "NL"], short_window=30, long_window=90, min_strength=0.2, series_map=series_map
        )
        self.assertEqual(len(graph["nodes"]), 4)
        edges_by_pair = {e["pair"]: e for e in graph["edges"]}
        self.assertGreater(edges_by_pair["SPY<->QQQ"]["pearson_short"], 0.8)
        self.assertLess(edges_by_pair["SPY<->^VIX"]["pearson_short"], -0.7)
        # Non-linear quadratic relation should show high dCor despite near-zero Pearson
        self.assertIn("SPY<->NL", edges_by_pair)
        self.assertGreater(edges_by_pair["SPY<->NL"]["distance_corr"], 0.4)

    def test_param_lab_sandbox(self) -> None:
        import numpy as np

        closes = 100.0 + np.cumsum(np.sin(np.linspace(0, 12, 80)) * 0.8 + 0.1)
        res = param_lab_cli.evaluate_kalman_params(
            closes, q_level=0.05, q_slope=0.005, r_obs=1.0, z_entry=0.8, hold_bars=3, mode="trend"
        )
        self.assertGreaterEqual(res["trades"], 1)

        h_sim = param_lab_cli.whatif_heston(spot=500.0, dte=30, v0=0.04, kappa=2.5, theta=0.05, xi=0.45, rho=-0.65)
        self.assertTrue(h_sim["feller_satisfied"])
        self.assertEqual(len(h_sim["smile"]), 5)

        e_sim = param_lab_cli.whatif_essvi(rho=-0.5, eta=0.8, gamma=0.25, theta=0.004, dte=30)
        self.assertTrue(e_sim["butterfly_arb_free"])


if __name__ == "__main__":
    unittest.main()
