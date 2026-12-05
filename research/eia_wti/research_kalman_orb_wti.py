"""Quantitative research on Intraday Breakout (ORB) & Kalman Filter for WTI Crude Oil (CL=F).

Uses 2 full years of 1h bars (2025 In-Sample vs 2026 Out-of-Sample, ~490 sessions)
and 60 days of 5m bars (Sep-Dec 2026, 49 sessions) with strictly causal execution
(entry on close of signal bar, zero look-ahead) and 3 bps (~$0.025/bbl) round-trip costs.
"""

from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import param_lab_cli as pl

DATA_DIR = Path(__file__).resolve().parent / "data"
COST_BPS_RT = 3.0  # Conservative CL=F round-trip slippage + commission (~2-3 ticks = ~$0.025/bbl)


def summarize_trades(rets_pct: list[float], cost_bps: float = COST_BPS_RT) -> dict[str, Any]:
    if not rets_pct:
        return {"trades": 0}
    arr_gross = np.asarray(rets_pct, dtype=float)
    arr_net = arr_gross - (cost_bps / 100.0)
    n = len(arr_net)

    def _stats(a: np.ndarray) -> dict[str, Any]:
        wins = a[a > 0]
        losses = a[a < 0]
        gw = float(np.sum(wins))
        gl = float(abs(np.sum(losses)))
        pf = round(gw / gl, 2) if gl > 1e-12 else (99.0 if gw > 0 else 0.0)
        mean_r = float(np.mean(a))
        std_r = float(np.std(a, ddof=1)) if n > 1 else 0.0
        t_stat, p_val = stats.ttest_1samp(a, 0.0) if (n > 2 and std_r > 1e-12) else (0.0, 1.0)
        eq = np.cumprod(1.0 + a / 100.0)
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.min((eq / peak - 1.0) * 100.0))
        return {
            "mean_bps": round(mean_r * 100.0, 1),
            "win_rate_pct": round(float(np.mean(a > 0) * 100.0), 1),
            "total_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
            "profit_factor": pf,
            "max_dd_pct": round(max_dd, 2),
            "t_stat": round(float(t_stat), 2),
            "p_val": round(float(p_val), 4),
        }

    return {
        "trades": int(n),
        "gross": _stats(arr_gross),
        "net_after_3bps": _stats(arr_net),
    }


def backtest_1h_orb(
    df_1h: pd.DataFrame,
    *,
    orb_hour_ny: int = 9,
    exit_hour_ny: int = 14,
    mode: str = "breakout",
    stop_mode: str = "none",
    kalman_series: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    kalman_filter: str = "all",
    orb_width_filter: str = "all",
    eia_dates: set[str] | None = None,
    eia_filter: str = "all",
) -> dict[str, Any]:
    """Strictly causal 1h ORB backtest:
    - Opening Range = `orb_hour_ny` bar (e.g. 09:00-10:00 NY).
    - Scans subsequent hours `(orb_hour_ny + 1) .. exit_hour_ny`.
    - Triggers on first bar whose CLOSE breaks > ORB_high (long in breakout, short in fade)
      or < ORB_low (short in breakout, long in fade).
    - Entry price = that breakout bar's CLOSE. Exit = `exit_hour_ny` bar's CLOSE (or stop hit on subsequent bar).
    """
    df = df_1h.copy()
    if kalman_series is not None:
        _, slopes, z_scores = kalman_series
        df["kf_slope"] = slopes
        df["kf_z"] = z_scores

    all_dates = sorted(df["date_ny"].unique().tolist())
    # Rolling 20-day median ORB width for causal narrow/wide filter
    recent_widths: list[float] = []

    rets_2025, rets_2026, rets_all = [], [], []
    for d in all_dates:
        if not (d.startswith("2025-") or d.startswith("2026-")):
            continue
        if eia_dates is not None:
            if eia_filter == "eia_only" and d not in eia_dates:
                continue
            if eia_filter == "non_eia" and d in eia_dates:
                continue

        day_bars = df[df["date_ny"] == d].sort_values("hour_ny")
        orb_bar = day_bars[day_bars["hour_ny"] == orb_hour_ny]
        exit_bar = day_bars[day_bars["hour_ny"] == exit_hour_ny]
        if orb_bar.empty or exit_bar.empty:
            continue

        orb_h = float(orb_bar.iloc[0]["high"])
        orb_l = float(orb_bar.iloc[0]["low"])
        orb_mid = 0.5 * (orb_h + orb_l)
        orb_w = (orb_h - orb_l) / max(orb_mid, 1e-9) * 100.0

        width_ok = True
        if len(recent_widths) >= 15:
            med_w = float(np.median(recent_widths[-20:]))
            if orb_width_filter == "narrow" and orb_w >= med_w:
                width_ok = False
            elif orb_width_filter == "wide" and orb_w < med_w:
                width_ok = False
        recent_widths.append(orb_w)
        if not width_ok:
            continue

        post_bars = day_bars[(day_bars["hour_ny"] > orb_hour_ny) & (day_bars["hour_ny"] <= exit_hour_ny)]
        if len(post_bars) < 2:
            continue

        entry_px = None
        direction = 0
        entry_idx = None

        # Only enter BEFORE the final exit bar so we have >=1h holding time
        for idx_pos in range(len(post_bars) - 1):
            row = post_bars.iloc[idx_pos]
            c = float(row["close"])
            if c > orb_h:
                raw_dir = 1
            elif c < orb_l:
                raw_dir = -1
            else:
                continue

            if kalman_series is not None and kalman_filter != "all":
                sl = float(row["kf_slope"])
                aligned = (raw_dir == 1 and sl > 0) or (raw_dir == -1 and sl < 0)
                if kalman_filter == "aligned" and not aligned:
                    break
                if kalman_filter == "divergent" and aligned:
                    break

            direction = raw_dir if mode == "breakout" else -raw_dir
            entry_px = c
            entry_idx = idx_pos
            break

        if entry_px is None or direction == 0:
            continue

        exit_px = float(post_bars.iloc[-1]["close"])
        if stop_mode == "orb_mid":
            for j in range(entry_idx + 1, len(post_bars)):
                b = post_bars.iloc[j]
                if direction == 1 and float(b["low"]) <= orb_mid:
                    exit_px = orb_mid
                    break
                if direction == -1 and float(b["high"]) >= orb_mid:
                    exit_px = orb_mid
                    break

        ret = direction * ((exit_px / entry_px) - 1.0) * 100.0
        rets_all.append(ret)
        if d.startswith("2025-"):
            rets_2025.append(ret)
        else:
            rets_2026.append(ret)

    return {
        "all_2025_2026": summarize_trades(rets_all),
        "in_sample_2025": summarize_trades(rets_2025),
        "oos_2026": summarize_trades(rets_2026),
    }


def backtest_5m_orb(
    df_5m: pd.DataFrame,
    *,
    start_hhmm: str = "09:00",
    orb_minutes: int = 30,
    exit_hhmm: str = "14:30",
    mode: str = "breakout",
    stop_mode: str = "none",
) -> dict[str, Any]:
    """Strictly causal 5m ORB backtest over recent 60 days (Sep-Dec 2026)."""
    rets = []
    for d, day_bars in df_5m.groupby("date_ny"):
        day_bars = day_bars.sort_values("time_ny").reset_index(drop=True)
        # Convert HH:MM to minutes since midnight
        mins = day_bars["time_ny"].apply(lambda s: int(s[:2]) * 60 + int(s[3:5]))
        sh, sm = map(int, start_hhmm.split(":"))
        eh, em = map(int, exit_hhmm.split(":"))
        t_start = sh * 60 + sm
        t_orb_end = t_start + orb_minutes
        t_exit = eh * 60 + em

        orb_bars = day_bars[(mins >= t_start) & (mins < t_orb_end)]
        post_bars = day_bars[(mins >= t_orb_end) & (mins <= t_exit)]
        if len(orb_bars) < max(orb_minutes // 5, 1) or len(post_bars) < 2:
            continue

        orb_h = float(orb_bars["high"].max())
        orb_l = float(orb_bars["low"].min())
        orb_mid = 0.5 * (orb_h + orb_l)

        entry_px = None
        direction = 0
        entry_idx = None
        for idx_pos in range(len(post_bars) - 1):
            c = float(post_bars.iloc[idx_pos]["close"])
            if c > orb_h:
                direction = 1 if mode == "breakout" else -1
                entry_px = c
                entry_idx = idx_pos
                break
            elif c < orb_l:
                direction = -1 if mode == "breakout" else 1
                entry_px = c
                entry_idx = idx_pos
                break

        if entry_px is None:
            continue

        exit_px = float(post_bars.iloc[-1]["close"])
        if stop_mode == "orb_mid":
            for j in range(entry_idx + 1, len(post_bars)):
                b = post_bars.iloc[j]
                if direction == 1 and float(b["low"]) <= orb_mid:
                    exit_px = orb_mid
                    break
                if direction == -1 and float(b["high"]) >= orb_mid:
                    exit_px = orb_mid
                    break

        rets.append(direction * ((exit_px / entry_px) - 1.0) * 100.0)

    return summarize_trades(rets)


def backtest_kalman_1h_is_vs_oos(df_1h: pd.DataFrame) -> dict[str, Any]:
    """Run causal Kalman Filter across parameter grid on 2025 (IS), then test strictly on 2026 (OOS)."""
    df = df_1h.sort_values("ts_utc").reset_index(drop=True)
    closes = df["close"].to_numpy(dtype=float)
    dates = df["date_ny"].to_numpy()

    def _eval_split(mode: str, ql: float, qs: float, ro: float, ze: float, hold: int, year_prefix: str) -> dict[str, Any]:
        # Strictly causal: run Kalman across full timeline so state carries forward without look-ahead,
        # but record trades only inside the target year_prefix!
        _, slopes, z_scores = pl._kalman_series(closes, ql, qs, ro)
        n = len(closes)
        rets = []
        i = 30
        while i < n - hold:
            if not str(dates[i]).startswith(year_prefix):
                i += 1
                continue
            z = float(z_scores[i])
            sl = float(slopes[i])
            sig = 0
            if mode == "trend":
                if z >= ze and sl > 0:
                    sig = 1
                elif z <= -ze and sl < 0:
                    sig = -1
            else:  # mean_reversion
                if z <= -ze:
                    sig = 1
                elif z >= ze:
                    sig = -1

            if sig != 0:
                rets.append(sig * ((closes[i + hold] / closes[i]) - 1.0) * 100.0)
                i += hold
            else:
                i += 1
        return summarize_trades(rets)

    grid_results = []
    for mode, ql, qs, ro, ze, hold in product(
        ("trend", "mean_reversion"),
        (0.02, 0.05, 0.15),
        (0.002, 0.01),
        (0.5, 1.0),
        (1.0, 1.5, 2.0),
        (3, 6, 12),
    ):
        is_res = _eval_split(mode, ql, qs, ro, ze, hold, "2025-")
        oos_res = _eval_split(mode, ql, qs, ro, ze, hold, "2026-")
        if is_res["trades"] >= 15 and oos_res["trades"] >= 15:
            grid_results.append(
                {
                    "params": {"mode": mode, "q_level": ql, "q_slope": qs, "r_obs": ro, "z_entry": ze, "hold_bars": hold},
                    "is_2025": is_res,
                    "oos_2026": oos_res,
                }
            )

    # Sort by 2025 In-Sample net t-stat (strictly without peeking at 2026!)
    trend_top = sorted(
        [r for r in grid_results if r["params"]["mode"] == "trend"],
        key=lambda x: x["is_2025"]["net_after_3bps"]["t_stat"],
        reverse=True,
    )[:5]
    mr_top = sorted(
        [r for r in grid_results if r["params"]["mode"] == "mean_reversion"],
        key=lambda x: x["is_2025"]["net_after_3bps"]["t_stat"],
        reverse=True,
    )[:5]

    # Also compute aggregate stability: % of ALL grid combos profitable net of 3bps in 2025 AND 2026
    def _agg(mode: str) -> dict[str, Any]:
        sub = [r for r in grid_results if r["params"]["mode"] == mode]
        is_pos = sum(1 for r in sub if r["is_2025"]["net_after_3bps"]["mean_bps"] > 0)
        oos_pos = sum(1 for r in sub if r["oos_2026"]["net_after_3bps"]["mean_bps"] > 0)
        both_pos = sum(
            1 for r in sub
            if r["is_2025"]["net_after_3bps"]["mean_bps"] > 0 and r["oos_2026"]["net_after_3bps"]["mean_bps"] > 0
        )
        return {
            "total_configs": len(sub),
            "is_2025_net_positive_pct": round(is_pos / max(len(sub), 1) * 100.0, 1),
            "oos_2026_net_positive_pct": round(oos_pos / max(len(sub), 1) * 100.0, 1),
            "both_years_net_positive_pct": round(both_pos / max(len(sub), 1) * 100.0, 1),
            "median_is_net_bps": round(float(np.median([r["is_2025"]["net_after_3bps"]["mean_bps"] for r in sub])), 1),
            "median_oos_net_bps": round(float(np.median([r["oos_2026"]["net_after_3bps"]["mean_bps"] for r in sub])), 1),
        }

    return {
        "trend_summary": _agg("trend"),
        "mean_reversion_summary": _agg("mean_reversion"),
        "top5_trend_selected_by_2025": trend_top,
        "top5_mr_selected_by_2025": mr_top,
    }


def main() -> None:
    df_1h = pd.read_csv(DATA_DIR / "wti_1h_2025_2026.csv").sort_values("ts_utc").reset_index(drop=True)
    df_5m = pd.read_csv(DATA_DIR / "wti_5m_recent60d.csv").sort_values("ts_utc").reset_index(drop=True)
    eia = pd.read_csv(DATA_DIR / "eia_wti_phase2_2023_2026.csv")
    eia_dates = set(eia["release_date"].astype(str).tolist())

    kf_series = pl._kalman_series(df_1h["close"].to_numpy(float), q_level=0.05, q_slope=0.005, r_obs=1.0)

    results: dict[str, Any] = {
        "cost_assumption": f"{COST_BPS_RT} bps round-trip (~$0.025/bbl on CL=F)",
        "1h_orb_2025_2026": {
            "ny_0900_breakout_no_stop": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout"),
            "ny_0900_breakout_mid_stop": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", stop_mode="orb_mid"),
            "ny_0900_fade_no_stop": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="fade"),
            "london_0300_to_1400_breakout": backtest_1h_orb(df_1h, orb_hour_ny=3, exit_hour_ny=14, mode="breakout"),
            "london_0300_to_0900_breakout": backtest_1h_orb(df_1h, orb_hour_ny=3, exit_hour_ny=9, mode="breakout"),
            "london_0300_to_0900_fade": backtest_1h_orb(df_1h, orb_hour_ny=3, exit_hour_ny=9, mode="fade"),
            "ny_0900_narrow_orb_breakout": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", orb_width_filter="narrow"),
            "ny_0900_wide_orb_breakout": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", orb_width_filter="wide"),
            "ny_0900_eia_days_only_breakout": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", eia_dates=eia_dates, eia_filter="eia_only"),
            "ny_0900_kalman_aligned_breakout": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", kalman_series=kf_series, kalman_filter="aligned"),
            "ny_0900_kalman_divergent_breakout": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", kalman_series=kf_series, kalman_filter="divergent"),
            "ny_0900_kalman_divergent_fade": backtest_1h_orb(df_1h, orb_hour_ny=9, exit_hour_ny=14, mode="fade", kalman_series=kf_series, kalman_filter="divergent"),
        },
        "5m_orb_recent60d": {
            "ny_0900_15m_orb_breakout": backtest_5m_orb(df_5m, start_hhmm="09:00", orb_minutes=15, exit_hhmm="14:30", mode="breakout"),
            "ny_0900_15m_orb_fade": backtest_5m_orb(df_5m, start_hhmm="09:00", orb_minutes=15, exit_hhmm="14:30", mode="fade"),
            "ny_0900_30m_orb_breakout": backtest_5m_orb(df_5m, start_hhmm="09:00", orb_minutes=30, exit_hhmm="14:30", mode="breakout"),
            "ny_0900_30m_orb_fade": backtest_5m_orb(df_5m, start_hhmm="09:00", orb_minutes=30, exit_hhmm="14:30", mode="fade"),
            "ny_0930_15m_orb_breakout": backtest_5m_orb(df_5m, start_hhmm="09:30", orb_minutes=15, exit_hhmm="14:30", mode="breakout"),
            "ny_0930_15m_orb_fade": backtest_5m_orb(df_5m, start_hhmm="09:30", orb_minutes=15, exit_hhmm="14:30", mode="fade"),
            "london_0300_30m_orb_breakout": backtest_5m_orb(df_5m, start_hhmm="03:00", orb_minutes=30, exit_hhmm="09:00", mode="breakout"),
            "london_0300_30m_orb_fade": backtest_5m_orb(df_5m, start_hhmm="03:00", orb_minutes=30, exit_hhmm="09:00", mode="fade"),
        },
        "kalman_1h_walkforward_2025_to_2026": backtest_kalman_1h_is_vs_oos(df_1h),
    }

    out_path = DATA_DIR / "kalman_orb_wti_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
