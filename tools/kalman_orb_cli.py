"""Kalman Filter + Opening Range Breakout (ORB) indicator CLI for AI agents.

Supports US equities/ETFs (Yahoo Finance intraday bars, NY 09:30 open) and
Hyperliquid crypto/HIP-3 perps (UTC 00:00 open). Pure NumPy, read-only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hyperliquid_cli
import yfinance_cli

NY = ZoneInfo("America/New_York")


def kalman_filter_trend(closes: np.ndarray, q_level: float = 0.05, q_slope: float = 0.005, r_obs: float = 1.0) -> dict[str, Any]:
    """2-state (level, slope) local linear trend Kalman Filter."""
    n = len(closes)
    if n < 5:
        raise ValueError("Need at least 5 bars for Kalman Filter.")

    # Scale noise relative to empirical price variance for asset-agnostic stability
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
        # Predict
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # Innovation
        y = float(closes[i]) - float((H @ x_pred)[0])
        S = float((H @ P_pred @ H.T + R)[0, 0])
        K = (P_pred @ H.T) / max(S, 1e-12)

        # Update
        x = x_pred + K[:, 0] * y
        P = (np.eye(2) - K @ H) @ P_pred

        levels[i] = x[0]
        slopes[i] = x[1]
        z_scores[i] = y / math.sqrt(max(S, 1e-12))

    last_close = float(closes[-1])
    last_kf = float(levels[-1])
    last_slope = float(slopes[-1])
    last_z = float(z_scores[-1])
    slope_pct = (last_slope / max(last_kf, 1e-9)) * 100.0

    if last_z > 2.0:
        kf_regime = "overbought_stretch"
    elif last_z < -2.0:
        kf_regime = "oversold_stretch"
    elif last_slope > 0:
        kf_regime = "bullish_trend"
    else:
        kf_regime = "bearish_trend"

    return {
        "kf_price": round(last_kf, 4),
        "kf_slope_per_bar": round(last_slope, 5),
        "kf_slope_pct_per_bar": round(slope_pct, 4),
        "kalman_zscore": round(last_z, 3),
        "residual": round(last_close - last_kf, 4),
        "kf_regime": kf_regime,
        "series_tail": [
            {"c": round(float(closes[j]), 4), "kf": round(float(levels[j]), 4), "z": round(float(z_scores[j]), 2)}
            for j in range(max(0, n - 8), n)
        ],
    }


def compute_orb_levels(
    bars: list[dict[str, Any]],
    *,
    orb_minutes: int = 15,
    session_tz: str = "NY",
) -> dict[str, Any]:
    """Compute Opening Range Breakout (ORB) high/low/mid and extension targets for the latest session."""
    if not bars:
        raise ValueError("No intraday bars available for ORB.")

    tz = NY if session_tz == "NY" else timezone.utc
    parsed = []
    for b in bars:
        dt = datetime.fromisoformat(b["t"].replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_local = dt.astimezone(tz)
        parsed.append((dt_local, b))

    latest_date = parsed[-1][0].date()
    session_bars = [(dt, b) for dt, b in parsed if dt.date() == latest_date]
    if session_tz == "NY":
        # Regular US market open 09:30 NY
        session_open = datetime(latest_date.year, latest_date.month, latest_date.day, 9, 30, tzinfo=NY)
        session_bars = [(dt, b) for dt, b in session_bars if dt >= session_open]
    else:
        session_open = datetime(latest_date.year, latest_date.month, latest_date.day, 0, 0, tzinfo=timezone.utc)

    if not session_bars:
        raise ValueError(f"No session bars found on {latest_date} ({session_tz}).")

    orb_end = session_open + timedelta(minutes=orb_minutes)
    orb_bars = [b for dt, b in session_bars if dt < orb_end]
    if not orb_bars:
        # Fallback to the first bar of the session if interval > orb_minutes
        orb_bars = [session_bars[0][1]]

    orb_high = max(float(b["h"]) for b in orb_bars)
    orb_low = min(float(b["l"]) for b in orb_bars)
    orb_mid = 0.5 * (orb_high + orb_low)
    orb_range = max(orb_high - orb_low, 0.0)
    last_close = float(session_bars[-1][1]["c"])
    orb_width_pct = round((orb_range / max(orb_mid, 1e-9)) * 100.0, 3)

    if last_close > orb_high:
        breakout_state = "above_orb_high"
    elif last_close < orb_low:
        breakout_state = "below_orb_low"
    else:
        breakout_state = "inside_orb"

    return {
        "session_date": str(latest_date),
        "session_tz": session_tz,
        "orb_minutes": orb_minutes,
        "orb_high": round(orb_high, 4),
        "orb_low": round(orb_low, 4),
        "orb_mid": round(orb_mid, 4),
        "orb_width_pct": orb_width_pct,
        "targets_up": [round(orb_high + 0.5 * orb_range, 4), round(orb_high + orb_range, 4)],
        "targets_down": [round(orb_low - 0.5 * orb_range, 4), round(orb_low - orb_range, 4)],
        "breakout_state": breakout_state,
    }


def analyze_kalman_orb(
    symbol: str,
    *,
    source: str = "auto",
    interval: str = "5m",
    orb_minutes: int = 15,
) -> dict[str, Any]:
    """Fetch intraday bars from Yahoo or Hyperliquid and compute Kalman + ORB confluence."""
    sym = symbol.strip()
    use_hl = source == "hyperliquid" or (source == "auto" and (sym.startswith("xyz:") or sym.upper() in {"BTC", "ETH", "SOL", "HYPE", "ARB", "AVAX", "DOGE", "SUI"}))

    if use_hl:
        hl_data = hyperliquid_cli.fetch_candles(sym, interval=interval, limit=180, tail=180)
        bars = hl_data["candles_tail"]
        session_tz = "UTC"
        data_source = "hyperliquid_info"
    else:
        yf_data = yfinance_cli.fetch_ohlcv(sym, range_str="5d", interval=interval, tail=300)
        bars = yf_data["bars_tail"]
        session_tz = "NY"
        data_source = "yahoo_chart_v8"

    closes = np.asarray([float(b["c"]) for b in bars], dtype=float)
    kf = kalman_filter_trend(closes)
    orb = compute_orb_levels(bars, orb_minutes=orb_minutes, session_tz=session_tz)

    # Confluence signal
    b_state = orb["breakout_state"]
    k_reg = kf["kf_regime"]
    if b_state == "above_orb_high" and k_reg in ("bullish_trend", "overbought_stretch"):
        confluence = "bullish_orb_with_kalman_trend"
    elif b_state == "below_orb_low" and k_reg in ("bearish_trend", "oversold_stretch"):
        confluence = "bearish_orb_with_kalman_trend"
    elif b_state == "inside_orb":
        confluence = "inside_orb_consolidation"
    else:
        confluence = "orb_kalman_divergence"

    return {
        "source": data_source,
        "symbol": sym,
        "interval": interval,
        "last_price": round(float(closes[-1]), 4),
        "kalman": kf,
        "orb": orb,
        "confluence": confluence,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kalman_orb_cli", description="Kalman Filter + ORB indicator CLI.")
    parser.add_argument("symbol", help="Ticker (SPY, QQQ, NVDA) or Hyperliquid coin (BTC, ETH, xyz:TSLA)")
    parser.add_argument("--source", choices=("auto", "yahoo", "hyperliquid"), default="auto")
    parser.add_argument("--interval", default="5m", help="Intraday bar interval (default: 5m)")
    parser.add_argument("--orb-minutes", type=int, default=15, help="Opening range window in minutes (default: 15)")
    parser.add_argument("--format", choices=("compact", "json"), default="compact")
    args = parser.parse_args(argv)

    try:
        out = analyze_kalman_orb(
            args.symbol,
            source=args.source,
            interval=args.interval,
            orb_minutes=args.orb_minutes,
        )
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
