"""Unit tests for standalone alpaca-options-quant."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpaca_options_quant import (
    RISK_FREE_RATE,
    _bsm_call_price_vec,
    _bsm_iv_from_call_vec,
    analyze_all,
    calibrate_essvi,
    calibrate_heston,
    compute_gex,
    compute_iv_skew,
    compute_term_surface,
    heston_call_prices_vec,
)


def _make_synthetic_snapshot(
    spot: float = 500.0,
    heston_params: tuple[float, float, float, float, float] = (0.04, 2.5, 0.05, 0.45, -0.65),
    dtes: tuple[int, ...] = (14, 30, 60),
) -> dict:
    asof = date(2026, 12, 2)
    strikes = np.linspace(spot * 0.84, spot * 1.16, 17)
    chains = {}

    for dte in dtes:
        exp_str = str(asof + timedelta(days=dte))
        T = dte / 365.0
        F = spot * math.exp(RISK_FREE_RATE * T)
        K_arr = strikes
        T_arr = np.full_like(K_arr, T)

        c_prices = heston_call_prices_vec(spot, K_arr, T_arr, RISK_FREE_RATE, heston_params)
        ivs = _bsm_iv_from_call_vec(c_prices, np.full_like(K_arr, F), K_arr, T_arr, RISK_FREE_RATE)

        call_rows, put_rows = [], []
        for idx, k_val in enumerate(K_arr):
            iv_val = float(ivs[idx]) if np.isfinite(ivs[idx]) else 0.22
            c_mid = float(c_prices[idx])
            p_mid = max(c_mid - spot + float(k_val) * math.exp(-RISK_FREE_RATE * T), 0.05)

            c_oi = int(1500 if abs(k_val - spot * 1.04) < 12 else 300)
            p_oi = int(1800 if abs(k_val - spot * 0.94) < 12 else 350)

            call_rows.append(
                {
                    "contract_symbol": f"SPY_{exp_str}_C_{k_val:.0f}",
                    "strike": float(k_val),
                    "openinterest": c_oi,
                    "bid": round(max(c_mid * 0.98, 0.01), 4),
                    "ask": round(max(c_mid * 1.02, 0.02), 4),
                    "impliedvolatility": iv_val,
                    "expiry": exp_str,
                    "option_type": "call",
                }
            )
            put_rows.append(
                {
                    "contract_symbol": f"SPY_{exp_str}_P_{k_val:.0f}",
                    "strike": float(k_val),
                    "openinterest": p_oi,
                    "bid": round(max(p_mid * 0.98, 0.01), 4),
                    "ask": round(max(p_mid * 1.02, 0.02), 4),
                    "impliedvolatility": iv_val,
                    "expiry": exp_str,
                    "option_type": "put",
                }
            )
        chains[exp_str] = (pd.DataFrame(call_rows), pd.DataFrame(put_rows))

    return {
        "spot": spot,
        "asof_date": asof,
        "chains": chains,
        "provenance": {
            "symbol": "SPY",
            "feed": "indicative",
            "stock_feed": "iex",
            "spot_timestamp": "2026-12-02T15:59:00+00:00",
            "quote_newest": "2026-12-02T15:59:00+00:00",
            "eligible_contracts": len(dtes) * len(strikes) * 2,
            "is_index_proxy": False,
        },
    }


class TestAlpacaOptionsQuant(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap = _make_synthetic_snapshot()

    def test_heston_reduces_to_bsm(self) -> None:
        S = 100.0
        K = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
        T = np.full_like(K, 30.0 / 365.0)
        sigma = 0.25
        bsm = _bsm_call_price_vec(S * np.exp(RISK_FREE_RATE * T), K, T, RISK_FREE_RATE, np.full_like(K, sigma))
        hest = heston_call_prices_vec(S, K, T, RISK_FREE_RATE, (sigma ** 2, 1.0, sigma ** 2, 0.001, 0.0))
        np.testing.assert_allclose(hest, bsm, atol=1e-4)

    def test_gex_multi_and_single_expiry(self) -> None:
        gex_all = compute_gex(self.snap, top_n=5)
        self.assertIsNone(gex_all["summary"]["max_pain"])
        self.assertGreater(gex_all["summary"]["call_gex_usd_1pct"], 0.0)
        self.assertLess(gex_all["summary"]["put_gex_usd_1pct"], 0.0)
        self.assertEqual(len(gex_all["top_strikes"]), 5)

        first_exp = sorted(self.snap["chains"].keys())[0]
        gex_one = compute_gex(self.snap, expiry=first_exp)
        self.assertIsNotNone(gex_one["summary"]["max_pain"])

    def test_iv_skew_negative_rr_on_negative_rho(self) -> None:
        skew = compute_iv_skew(self.snap, target_dte=30)
        m = skew["metrics"]
        self.assertGreater(m["atm_iv_pct"], 10.0)
        self.assertIsNotNone(m["rr_25d_vol_pts"])
        self.assertGreater(m["rr_25d_vol_pts"], 0.0)
        self.assertLess(m["atm_slope_dk"], 0.0)

    def test_term_surface(self) -> None:
        surf = compute_term_surface(self.snap)
        self.assertEqual(surf["term_summary"]["expiries_count"], 3)
        self.assertEqual(surf["term_summary"]["calendar_arb_violations"], 0)
        self.assertEqual(len(surf["iv_matrix_pct"]), 3)

    def test_essvi_calibration_and_arb_free(self) -> None:
        res = calibrate_essvi(self.snap, eval_k=[-0.1, 0.0, 0.1])
        self.assertTrue(res["diagnostics"]["calendar_arb_free"])
        self.assertTrue(res["diagnostics"]["butterfly_arb_free"])
        self.assertLess(res["diagnostics"]["rmse_iv_bps"], 80.0)
        self.assertEqual(len(res["evaluated"]), 3)

    def test_heston_calibration_and_gex_comparison(self) -> None:
        res = calibrate_heston(self.snap, min_dte=7, max_dte=90, with_gex=True)
        self.assertLess(res["diagnostics"]["rmse_iv_bps"], 50.0)
        self.assertLess(res["params"]["rho"], 0.0)
        self.assertIn("gex_comparison", res)

    def test_analyze_all_and_mcp_stdio(self) -> None:
        with patch("alpaca_options_quant.load_alpaca_snapshot", return_value=self.snap):
            full = analyze_all("SPY")
        for section in ("gex", "iv_skew", "term_surface", "essvi", "heston"):
            self.assertIn(section, full)
            self.assertNotIn("error", full[section])

        proc = subprocess.run(
            [sys.executable, "alpaca_options_mcp.py"],
            input='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n',
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0)
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[1]["result"]["tools"]), 6)


if __name__ == "__main__":
    unittest.main()
