"""Free-parameter experimentation sandbox CLI for AI agents ('coba-coba' / hypothesis testing).

Allows an AI agent to freely invent and test custom parameters for:
1. Kalman Filter trend/mean-reversion strategies (single run or multi-parameter grid sweep)
2. Heston stochastic volatility what-if smiles & Feller checks
3. eSSVI volatility smile & butterfly-arbitrage checks
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
import os
import sys
from typing import Any

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_HERE, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import hyperliquid_cli
import yfinance_cli
from alpaca_options_quant import (
    RISK_FREE_RATE,
    _bsm_iv_from_call_vec,
    _essvi_total_variance,
    heston_call_prices_vec,
)


def _kalman_series(closes: np.ndarray, q_level: float, q_slope: float, r_obs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    diffs = np.diff(closes)
    scale_var = max(float(np.var(diffs)) if len(diffs) > 1 else 1e-4, 1e-8)

    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)
    Q = np.array([[q_level * scale_var, 0.0], [0.0, q_slope * scale_var]], dtype=float)
    R = np.array([[r_obs * scale_var]], dtype=float)

    x = np.array([float(closes[0]), 0.0], dtype=float)
    P = np.eye(2, dtype=float) * scale_var * 10.0

    levels = np.empty(n, dtype=float)
    slopes = np.empty(n, dtype=float)
    z_scores = np.empty(n, dtype=float)
    for i in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        y = float(closes[i]) - float((H @ x_pred)[0])
        S = float((H @ P_pred @ H.T + R)[0, 0])
        K = (P_pred @ H.T) / max(S, 1e-12)
        x = x_pred + K[:, 0] * y
        P = (np.eye(2) - K @ H) @ P_pred
        levels[i], slopes[i], z_scores[i] = x[0], x[1], y / math.sqrt(max(S, 1e-12))
    return levels, slopes, z_scores


def evaluate_kalman_params(
    closes: np.ndarray,
    *,
    q_level: float,
    q_slope: float,
    r_obs: float,
    z_entry: float,
    hold_bars: int,
    mode: str = "trend",
) -> dict[str, Any]:
    """Causal walk-forward evaluation of custom Kalman parameters (no look-ahead)."""
    n = len(closes)
    if n < hold_bars + 15:
        raise ValueError("Insufficient bars for Kalman parameter evaluation.")

    _, slopes, z_scores = _kalman_series(closes, q_level, q_slope, r_obs)
    trade_rets = []
    i = 10
    while i < n - hold_bars:
        z = z_scores[i]
        sl = slopes[i]
        signal = 0
        if mode == "trend":
            if z >= z_entry and sl > 0:
                signal = 1
            elif z <= -z_entry and sl < 0:
                signal = -1
        else:  # mean_reversion
            if z <= -z_entry:
                signal = 1
            elif z >= z_entry:
                signal = -1

        if signal != 0:
            fwd_ret = signal * ((closes[i + hold_bars] / closes[i]) - 1.0)
            trade_rets.append(float(fwd_ret))
            i += hold_bars  # non-overlapping trades
        else:
            i += 1

    if not trade_rets:
        return {
            "params": {"q_level": q_level, "q_slope": q_slope, "r_obs": r_obs, "z_entry": z_entry, "hold_bars": hold_bars, "mode": mode},
            "trades": 0,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "total_return_pct": 0.0,
            "profit_factor": None,
            "sharpe_proxy": None,
        }

    arr = np.asarray(trade_rets, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    win_rate = float(np.mean(arr > 0) * 100.0)
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)
    equity = np.cumprod(1.0 + arr)
    total_ret = float((equity[-1] - 1.0) * 100.0)
    std_r = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = round(float(np.mean(arr) / std_r * math.sqrt(len(arr))), 2) if std_r > 1e-12 else None

    return {
        "params": {"q_level": q_level, "q_slope": q_slope, "r_obs": r_obs, "z_entry": z_entry, "hold_bars": hold_bars, "mode": mode},
        "trades": int(len(arr)),
        "win_rate_pct": round(win_rate, 1),
        "avg_return_pct": round(float(np.mean(arr) * 100.0), 3),
        "total_return_pct": round(total_ret, 2),
        "profit_factor": pf,
        "sharpe_proxy": sharpe,
    }


def run_kalman_lab(
    symbol: str,
    *,
    source: str = "auto",
    interval: str = "1h",
    range_str: str = "3mo",
    q_levels: list[float],
    q_slopes: list[float],
    r_obs_list: list[float],
    z_entries: list[float],
    hold_bars: int = 3,
    mode: str = "trend",
) -> dict[str, Any]:
    sym = symbol.strip()
    use_hl = source == "hyperliquid" or (source == "auto" and (sym.startswith("xyz:") or sym.upper() in {"BTC", "ETH", "SOL", "HYPE"}))
    if use_hl:
        bars = hyperliquid_cli.fetch_candles(sym, interval=interval, limit=300, tail=300)["candles_tail"]
        data_src = "hyperliquid_info"
    else:
        bars = yfinance_cli.fetch_ohlcv(sym, range_str=range_str, interval=interval, tail=500)["bars_tail"]
        data_src = "yahoo_chart_v8"

    closes = np.asarray([float(b["c"]) for b in bars], dtype=float)
    results = []
    for ql, qs, ro, ze in product(q_levels, q_slopes, r_obs_list, z_entries):
        results.append(
            evaluate_kalman_params(
                closes,
                q_level=ql,
                q_slope=qs,
                r_obs=ro,
                z_entry=ze,
                hold_bars=hold_bars,
                mode=mode,
            )
        )

    results.sort(key=lambda r: (r["trades"] >= 5, r["sharpe_proxy"] or -999.0, r["total_return_pct"]), reverse=True)
    return {
        "source": data_src,
        "symbol": sym,
        "interval": interval,
        "bars_tested": int(len(closes)),
        "combinations_tested": len(results),
        "top_results": results[:8],
        "warning": "Exploratory parameter sweep only; beware small-sample and in-sample overfitting.",
    }


def whatif_heston(
    spot: float,
    dte: int,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    strikes: list[float] | None = None,
) -> dict[str, Any]:
    T_val = max(dte, 1) / 365.0
    K = np.asarray(strikes or [round(spot * m, 2) for m in (0.90, 0.95, 1.0, 1.05, 1.10)], dtype=float)
    T = np.full_like(K, T_val)
    F = spot * np.exp(RISK_FREE_RATE * T)
    params = (v0, kappa, theta, xi, rho)
    c_px = heston_call_prices_vec(spot, K, T, RISK_FREE_RATE, params)
    ivs = _bsm_iv_from_call_vec(c_px, F, K, T, RISK_FREE_RATE)
    feller_lhs = 2.0 * kappa * theta
    feller_rhs = xi * xi
    return {
        "spot": spot,
        "dte": dte,
        "params": {"v0": v0, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho},
        "feller_satisfied": bool(feller_lhs > feller_rhs),
        "feller_ratio": round(feller_lhs / max(feller_rhs, 1e-12), 3),
        "smile": [
            {"strike": float(kv), "call_price": round(float(cp), 4), "iv_pct": round(float(ivv * 100.0), 2) if np.isfinite(ivv) else None}
            for kv, cp, ivv in zip(K, c_px, ivs)
        ],
    }


def whatif_essvi(rho: float, eta: float, gamma: float, theta: float, dte: int, k_vals: list[float] | None = None) -> dict[str, Any]:
    T_val = max(dte, 1) / 365.0
    k_arr = np.asarray(k_vals or [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15], dtype=float)
    w = _essvi_total_variance(k_arr, np.full_like(k_arr, theta), rho, eta, gamma)
    iv_pct = np.sqrt(np.maximum(w, 1e-10) / T_val) * 100.0
    phi = eta * (theta ** (-gamma))
    cond1 = theta * phi * (1.0 + abs(rho)) <= 4.0
    cond2 = theta * (phi ** 2) * (1.0 + abs(rho)) <= 4.0
    return {
        "dte": dte,
        "params": {"rho": rho, "eta": eta, "gamma": gamma, "theta": theta},
        "butterfly_arb_free": bool(cond1 and cond2),
        "smile": [{"k": round(float(kv), 4), "iv_pct": round(float(ivv), 2)} for kv, ivv in zip(k_arr, iv_pct)],
    }


def _parse_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="param_lab_cli", description="Free-parameter experimentation sandbox for AI agents.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_k = sub.add_parser("kalman-test", help="Test custom or grid-swept Kalman Filter parameters")
    p_k.add_argument("symbol")
    p_k.add_argument("--source", choices=("auto", "yahoo", "hyperliquid"), default="auto")
    p_k.add_argument("--interval", default="1h")
    p_k.add_argument("--range", dest="range_str", default="3mo")
    p_k.add_argument("--q-level", default="0.02,0.05,0.15")
    p_k.add_argument("--q-slope", default="0.002,0.01")
    p_k.add_argument("--r-obs", default="0.5,1.0")
    p_k.add_argument("--z-entry", default="1.0,1.5,2.0")
    p_k.add_argument("--hold-bars", type=int, default=3)
    p_k.add_argument("--mode", choices=("trend", "mean_reversion"), default="trend")
    p_k.add_argument("--format", choices=("compact", "json"), default="compact")

    p_h = sub.add_parser("whatif-heston", help="Simulate Heston smile with custom parameters")
    p_h.add_argument("--spot", type=float, required=True)
    p_h.add_argument("--dte", type=int, default=30)
    p_h.add_argument("--v0", type=float, default=0.04)
    p_h.add_argument("--kappa", type=float, default=2.0)
    p_h.add_argument("--theta", type=float, default=0.05)
    p_h.add_argument("--xi", type=float, default=0.45)
    p_h.add_argument("--rho", type=float, default=-0.65)
    p_h.add_argument("--strikes", default=None)
    p_h.add_argument("--format", choices=("compact", "json"), default="compact")

    p_e = sub.add_parser("whatif-essvi", help="Simulate eSSVI smile & check butterfly arb with custom parameters")
    p_e.add_argument("--rho", type=float, default=-0.5)
    p_e.add_argument("--eta", type=float, default=0.8)
    p_e.add_argument("--gamma", type=float, default=0.25)
    p_e.add_argument("--theta", type=float, default=0.004)
    p_e.add_argument("--dte", type=int, default=30)
    p_e.add_argument("--k", default=None)
    p_e.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "kalman-test":
            out = run_kalman_lab(
                args.symbol,
                source=args.source,
                interval=args.interval,
                range_str=args.range_str,
                q_levels=_parse_floats(args.q_level),
                q_slopes=_parse_floats(args.q_slope),
                r_obs_list=_parse_floats(args.r_obs),
                z_entries=_parse_floats(args.z_entry),
                hold_bars=args.hold_bars,
                mode=args.mode,
            )
        elif args.cmd == "whatif-heston":
            strikes = _parse_floats(args.strikes) if args.strikes else None
            out = whatif_heston(args.spot, args.dte, args.v0, args.kappa, args.theta, args.xi, args.rho, strikes=strikes)
        elif args.cmd == "whatif-essvi":
            k_vals = _parse_floats(args.k) if args.k else None
            out = whatif_essvi(args.rho, args.eta, args.gamma, args.theta, args.dte, k_vals=k_vals)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
