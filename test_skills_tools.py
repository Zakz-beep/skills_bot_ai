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
import oil_hmm_cli
import param_lab_cli
import spx_regime_cli
import wti_satellite_eye_cli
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

    def test_wti_satellite_eye_mocked(self) -> None:
        # 1. Mock Open-Meteo weather with a Permian freeze-off (-9.5C) and high cloud cover at Gulf Refineries (80%)
        mock_weather_json = [
            {
                "current": {"temperature_2m": -6.0, "wind_speed_10m": 18.0, "cloud_cover": 10},
                "daily": {
                    "time": ["2026-12-03", "2026-12-04", "2026-12-05"],
                    "temperature_2m_min": [-2.0, -9.5, -5.0],
                    "wind_speed_10m_max": [20.0, 25.0, 18.0],
                    "cloud_cover_mean": [10, 5, 10],
                },
            },
            {
                "current": {"temperature_2m": 15.0, "wind_speed_10m": 12.0, "cloud_cover": 25},
                "daily": {
                    "time": ["2026-12-03", "2026-12-04", "2026-12-05"],
                    "temperature_2m_min": [12.0, 11.0, 10.0],
                    "wind_speed_10m_max": [15.0, 18.0, 14.0],
                    "cloud_cover_mean": [20, 30, 25],
                },
            },
            {
                "current": {"temperature_2m": -12.0, "wind_speed_10m": 22.0, "cloud_cover": 20},
                "daily": {
                    "time": ["2026-12-03", "2026-12-04", "2026-12-05"],
                    "temperature_2m_min": [-10.0, -14.0, -12.0],
                    "wind_speed_10m_max": [25.0, 22.0, 20.0],
                    "cloud_cover_mean": [20, 20, 15],
                },
            },
            {
                "current": {"temperature_2m": 2.0, "wind_speed_10m": 15.0, "cloud_cover": 15},
                "daily": {
                    "time": ["2026-12-03", "2026-12-04", "2026-12-05"],
                    "temperature_2m_min": [0.0, -3.0, -1.0],
                    "wind_speed_10m_max": [18.0, 20.0, 15.0],
                    "cloud_cover_mean": [15, 25, 10],
                },
            },
            {
                "current": {"temperature_2m": 16.0, "wind_speed_10m": 30.0, "cloud_cover": 85},
                "daily": {
                    "time": ["2026-12-03", "2026-12-04", "2026-12-05"],
                    "temperature_2m_min": [14.0, 13.0, 12.0],
                    "wind_speed_10m_max": [30.0, 62.0, 35.0],
                    "cloud_cover_mean": [15, 80, 75],
                },
            },
        ]

        # 2. Mock NASA FIRMS VIIRS 7d CSV:
        #    - Permian: baseline ~10 MW/day, jumps to 30 MW on 2026-12-04 -> elevated_flaring_or_run
        #    - Gulf Refineries: baseline ~40 MW/day, drops to 2 MW on 2026-12-04 WITH 80% cloud cover -> cloud_obscured_drop
        csv_lines = ["latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,version,bright_ti5,frp,daynight"]
        for d in ("2026-12-02", "2026-12-03"):
            csv_lines.append(f"31.90,-102.10,330,0.4,0.4,{d},0800,N20,n,2.0NRT,290,10.0,N")
            csv_lines.append(f"29.90,-93.90,340,0.4,0.4,{d},0800,N20,n,2.0NRT,295,40.0,N")
        csv_lines.append("31.90,-102.10,345,0.4,0.4,2026-12-04,0800,N20,n,2.0NRT,290,30.0,N")
        csv_lines.append("29.90,-93.90,320,0.4,0.4,2026-12-04,0800,N20,n,2.0NRT,290,2.0,N")
        mock_csv = "\n".join(csv_lines)

        mock_stac = {
            "features": [
                {
                    "id": "S1D_IW_GRDH_TEST_SCENE",
                    "properties": {"datetime": "2026-12-03T00:15:00Z", "platform": "sentinel-1d"},
                }
            ]
        }

        with (
            patch.object(wti_satellite_eye_cli, "_fetch_json", side_effect=[mock_weather_json, mock_stac, mock_stac, mock_stac, mock_stac]),
            patch.object(wti_satellite_eye_cli, "_fetch_text", return_value=mock_csv),
        ):
            scan = wti_satellite_eye_cli.run_full_scan(include_price=False)
            self.assertIn("permian_basin:freeze_off_risk(min=-9.5C)", scan["weather"]["alerts"])
            self.assertIn("gulf_refineries:high_wind_risk(max=62.0kmh)", scan["weather"]["alerts"])
            self.assertEqual(scan["thermal"]["hubs"]["permian_basin"]["thermal_regime"], "elevated_flaring_or_run")
            self.assertEqual(scan["thermal"]["hubs"]["gulf_refineries"]["thermal_regime"], "cloud_obscured_drop")
            self.assertEqual(scan["imagery_catalog"]["cushing_ok"]["latest_sar_s1"][0]["id"], "S1D_IW_GRDH_TEST_SCENE")

        # 3. Verify CLI argument validation on bad --bbox
        rc = wti_satellite_eye_cli.main(["imagery", "--bbox", "1,2,3"])
        self.assertEqual(rc, 1)

    def test_oil_hmm_wti_brent_regimes_and_optimizer(self) -> None:
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(123)
        # Synthesize 320 bars alternating between calm bullish regime and high-vol shock regime
        n = 320
        wti_px = [75.0]
        brent_px = [79.0]
        rows = []
        for i in range(n):
            high_vol = (80 <= i < 150) or (230 <= i < 290)
            vol = 0.028 if high_vol else 0.006
            drift = -0.003 if high_vol else 0.0012
            rw = drift + rng.normal(0.0, vol)
            rb = drift + 0.9 * (rw - drift) + rng.normal(0.0, vol * 0.35)
            cw = wti_px[-1] * float(np.exp(rw))
            cb = brent_px[-1] * float(np.exp(rb))
            wti_px.append(cw)
            brent_px.append(cb)
            rng_span = abs(rw) + (0.022 if high_vol else 0.004)
            rows.append(
                {
                    "ts": f"2025-{(i // 28) % 12 + 1:02d}-{(i % 28) + 1:02d}_{i:03d}",
                    "open_wti": cw * (1.0 - 0.2 * rw),
                    "high_wti": cw * (1.0 + 0.5 * rng_span),
                    "low_wti": cw * (1.0 - 0.5 * rng_span),
                    "close_wti": cw,
                    "volume_wti": 300000.0,
                    "open_brent": cb * (1.0 - 0.2 * rb),
                    "high_brent": cb * (1.0 + 0.5 * rng_span),
                    "low_brent": cb * (1.0 - 0.5 * rng_span),
                    "close_brent": cb,
                    "volume_brent": 250000.0,
                }
            )
        df_syn = pd.DataFrame(rows)

        snap = oil_hmm_cli.run_regime_snapshot(instrument="joint", interval="1d", n_states=2, df_override=df_syn)
        self.assertEqual(snap["model_config"]["n_states"], 2)
        probs_sum = sum(snap["current"]["causal_state_probs"].values())
        self.assertAlmostEqual(probs_sum, 1.0, places=3)
        # Canonical ordering: state 0 must have strictly lower annualized vol than state 1
        p0, p1 = snap["regime_profiles"][0], snap["regime_profiles"][1]
        self.assertLess(p0["wti_ann_vol_pct"], p1["wti_ann_vol_pct"])

        opt = oil_hmm_cli.optimize_oil_hmm(instrument="wti", interval="1d", df_override=df_syn)
        self.assertGreater(opt["configs_evaluated"], 0)
        self.assertGreater(opt["best_overall"]["oos_vol_separation_ratio"], 1.3)

        bt = oil_hmm_cli.walkforward_backtest_oil_hmm(
            instrument="joint", interval="1d", n_states=2, min_train_bars=120, refit_every=40, df_override=df_syn
        )
        self.assertGreater(bt["oos_bars_tested"], 100)

    def test_spx_regime_cli_mocked(self) -> None:
        import io
        import json
        import math
        from contextlib import redirect_stdout
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(77)
        n = 300
        dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d").tolist()
        px = 5800.0
        vix = 16.0
        y10 = 4.25
        spx_rows, vix_rows, tnx_rows = [], [], []
        for i, dt in enumerate(dates):
            shock = 120 <= i < 165
            vol = 0.022 if shock else 0.006
            drift = -0.002 if shock else 0.0008
            r = drift + float(rng.normal(0.0, vol))
            px = px * math.exp(r)
            vix = float(np.clip(16.0 + (12.0 if shock else 0.0) + rng.normal(0.0, 1.2), 11.0, 50.0))
            y10 = float(np.clip(y10 + (0.015 if shock else rng.normal(0.0, 0.008)), 3.0, 6.0))
            span = max(abs(r), 0.005) * px
            spx_rows.append({"date_ny": dt, "open": px * 0.999, "high": px + 0.5 * span, "low": px - 0.5 * span, "close": px, "volume": 4.0e9})
            vix_rows.append({"date_ny": dt, "open": vix, "high": vix + 0.5, "low": vix - 0.5, "close": vix, "volume": 0.0})
            tnx_rows.append({"date_ny": dt, "open": y10, "high": y10, "low": y10, "close": y10, "volume": 0.0})

        df_spx = pd.DataFrame(spx_rows)
        df_vix = pd.DataFrame(vix_rows)
        df_tnx = pd.DataFrame(tnx_rows)

        def _mock_yf(symbol: str, range_str: str = "5y") -> pd.DataFrame:
            if symbol == "^GSPC":
                return df_spx.copy()
            if symbol == "^VIX":
                return df_vix.copy()
            if symbol == "^TNX":
                return df_tnx.copy()
            raise ValueError(symbol)

        with patch.object(spx_regime_cli, "_fetch_yf_daily", side_effect=_mock_yf):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_reg = spx_regime_cli.main(["regime", "--source", "live", "--warmup", "60", "--step", "63", "--tail", "3", "--format", "compact"])
            self.assertEqual(rc_reg, 0)
            snap = json.loads(buf.getvalue())
            self.assertIn(snap["module1_regime_label"]["code"], ("R0", "R1", "R2", "R3", "R4"))
            self.assertAlmostEqual(sum(snap["module1_regime_label"]["hmm_causal_probs"]), 1.0, places=2)
            self.assertEqual(len(snap["recent_tail"]), 3)
            self.assertGreaterEqual(snap["module3_allocation"]["sure_coresat_70_30_pct"], 0.0)
            self.assertLessEqual(snap["module3_allocation"]["sure_coresat_70_30_pct"], 130.0)
            self.assertTrue(snap["module2_risk_gauge"]["har_includes_vix"])

            buf_bt = io.StringIO()
            with redirect_stdout(buf_bt):
                rc_bt = spx_regime_cli.main(["backtest", "--source", "live", "--warmup", "60", "--step", "63", "--format", "compact"])
            self.assertEqual(rc_bt, 0)
            bt = json.loads(buf_bt.getvalue())
            self.assertGreater(bt["config"]["eval_days"], 150)
            self.assertEqual(len(bt["summary_metrics"]), 6)

            buf_pol = io.StringIO()
            with redirect_stdout(buf_pol):
                rc_pol = spx_regime_cli.main(["policy", "--source", "live", "--warmup", "60", "--step", "63", "--format", "compact"])
            self.assertEqual(rc_pol, 0)
            pol = json.loads(buf_pol.getvalue())
            self.assertEqual(len(pol["policy_table"]), 12)
            self.assertEqual(sum(1 for r in pol["policy_table"] if r["is_active_today"]), 1)


if __name__ == "__main__":
    unittest.main()
