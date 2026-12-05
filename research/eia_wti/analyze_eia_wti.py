"""Comprehensive quantitative & econometric analysis of WTI price reactions to EIA Weekly Oil Inventories (2023-2025).

Computes:
1. Dataset integrity, summary stats (Actual, Forecast, Surprise) by year (2023, 2024, 2025)
2. Intraday 1h (2025) reaction around 10:30 AM NY release (+30m, +90m, +4h, NY close)
3. Daily & NY-session (CL=F & USO) event-window returns, volatility expansion, and T+1..T+5 drift (2023-2025)
4. Multi-factor "Full Barrel" OLS regression (Headline Surprise, Cushing, Gasoline, Distillate, API Whisper, DXY)
5. Non-linear coupling (Spearman, Distance Correlation), surprise bucket hit-rates, Cushing scarcity regime (Theory of Storage), and WTI-Brent spread reaction.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

NY = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 4:
        return 0.0
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float(np.mean(A * B))
    dcov2_xx = float(np.mean(A * A))
    dcov2_yy = float(np.mean(B * B))
    denom = math.sqrt(max(dcov2_xx * dcov2_yy, 0.0))
    return math.sqrt(max(dcov2_xy, 0.0) / denom) if denom > 1e-12 else 0.0


def ols_summary(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    """Pure NumPy/SciPy OLS with HC1 heteroskedasticity-robust standard errors and t-stats."""
    n, k_raw = X.shape
    Xd = np.column_stack([np.ones(n), X])
    names = ["intercept"] + feature_names
    k = Xd.shape[1]

    xtx_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = xtx_inv @ (Xd.T @ y)
    resid = y - Xd @ beta

    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (rss / tss) if tss > 1e-12 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - k, 1)

    # HC1 robust covariance
    scale = n / max(n - k, 1)
    meat = (Xd * (resid[:, None] ** 2)).T @ Xd * scale
    cov_hc1 = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc1), 1e-18))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=max(n - k, 1)))

    coeffs = {}
    for nm, b, s, t, p in zip(names, beta, se, t_stats, p_vals):
        coeffs[nm] = {
            "coef": round(float(b), 4),
            "se_hc1": round(float(s), 4),
            "t_stat": round(float(t), 3),
            "p_value": round(float(p), 4),
        }
    return {
        "n": int(n),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "coefficients": coeffs,
    }


def pair_metrics(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    m = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    xa = x[m].to_numpy(dtype=float)
    ya = y[m].to_numpy(dtype=float)
    n = len(xa)
    if n < 5:
        return {"n": n}
    pear_r, pear_p = stats.pearsonr(xa, ya)
    spear_r, spear_p = stats.spearmanr(xa, ya)
    dcor = distance_correlation(xa, ya)
    ols = ols_summary(xa[:, None], ya, ["x"])
    slope_info = ols["coefficients"]["x"]
    # Directional hit rate: Surprise < 0 -> y > 0 OR Surprise > 0 -> y < 0 (excluding exact 0)
    nz = (xa != 0) & (ya != 0)
    hit_inv = float(np.mean(np.sign(xa[nz]) == -np.sign(ya[nz])) * 100.0) if np.any(nz) else None
    return {
        "n": int(n),
        "pearson_r": round(float(pear_r), 3),
        "pearson_p": round(float(pear_p), 4),
        "spearman_rho": round(float(spear_r), 3),
        "spearman_p": round(float(spear_p), 4),
        "dcor": round(float(dcor), 3),
        "beta_pct_per_mbbl": slope_info["coef"],
        "t_stat_hc1": slope_info["t_stat"],
        "r2": ols["r2"],
        "inverse_hit_rate_pct": round(hit_inv, 1) if hit_inv is not None else None,
    }


def main() -> None:
    eia = pd.read_csv(DATA_DIR / "eia_crude_inventories_2023_2025.csv")
    wti = pd.read_csv(DATA_DIR / "wti_daily_2023_2025.csv")
    brent = pd.read_csv(DATA_DIR / "brent_daily_2023_2025.csv")
    dxy = pd.read_csv(DATA_DIR / "dxy_daily_2023_2025.csv")
    uso = pd.read_csv(DATA_DIR / "uso_daily_2023_2025.csv")
    wti_1h = pd.read_csv(DATA_DIR / "wti_1h_2025.csv")

    # Prepare daily lookup tables
    wti = wti.sort_values("date_ny").reset_index(drop=True)
    wti["prev_close"] = wti["close"].shift(1)
    wti["ret_cc_pct"] = ((wti["close"] / wti["prev_close"]) - 1.0) * 100.0
    wti["ret_oc_pct"] = ((wti["close"] / wti["open"]) - 1.0) * 100.0
    wti["ret_ov_pct"] = ((wti["open"] / wti["prev_close"]) - 1.0) * 100.0
    wti["range_pct"] = ((wti["high"] - wti["low"]) / wti["open"]) * 100.0
    wti["fwd_1d_pct"] = ((wti["close"].shift(-1) / wti["close"]) - 1.0) * 100.0
    wti["fwd_3d_pct"] = ((wti["close"].shift(-3) / wti["close"]) - 1.0) * 100.0
    wti["fwd_5d_pct"] = ((wti["close"].shift(-5) / wti["close"]) - 1.0) * 100.0
    wti["rv_20d_prior"] = (np.log(wti["close"] / wti["prev_close"]).rolling(20).std().shift(1) * math.sqrt(252) * 100.0)

    brent_s = brent.set_index("date_ny")["close"]
    wti["brent_close"] = wti["date_ny"].map(brent_s)
    wti["wti_brent_spread"] = wti["close"] - wti["brent_close"]
    wti["spread_chg_1d"] = wti["wti_brent_spread"] - wti["wti_brent_spread"].shift(1)

    dxy = dxy.sort_values("date_ny").reset_index(drop=True)
    dxy["dxy_ret_cc_pct"] = ((dxy["close"] / dxy["close"].shift(1)) - 1.0) * 100.0
    dxy_s = dxy.set_index("date_ny")["dxy_ret_cc_pct"]

    uso = uso.sort_values("date_ny").reset_index(drop=True)
    uso["uso_prev_close"] = uso["close"].shift(1)
    uso["uso_ret_oc_pct"] = ((uso["close"] / uso["open"]) - 1.0) * 100.0  # 09:30 NY -> 16:00 NY!
    uso["uso_ret_ov_pct"] = ((uso["open"] / uso["uso_prev_close"]) - 1.0) * 100.0  # 16:00 T-1 -> 09:30 T (captures API!)
    uso["uso_ret_cc_pct"] = ((uso["close"] / uso["uso_prev_close"]) - 1.0) * 100.0

    # Merge event dataset with WTI, DXY, USO on release_date == date_ny
    wti_cols = [
        "date_ny", "open", "high", "low", "close", "volume", "prev_close",
        "ret_cc_pct", "ret_oc_pct", "ret_ov_pct", "range_pct",
        "fwd_1d_pct", "fwd_3d_pct", "fwd_5d_pct", "rv_20d_prior",
        "wti_brent_spread", "spread_chg_1d",
    ]
    merged = eia.merge(wti[wti_cols], left_on="release_date", right_on="date_ny", how="left")
    merged["dxy_ret_cc_pct"] = merged["release_date"].map(dxy_s)
    merged = merged.merge(
        uso[["date_ny", "uso_ret_oc_pct", "uso_ret_ov_pct", "uso_ret_cc_pct"]],
        left_on="release_date",
        right_on="date_ny",
        how="left",
        suffixes=("", "_uso"),
    )
    if "date_ny_uso" in merged.columns:
        merged.drop(columns=["date_ny_uso"], inplace=True)

    # Derived surprise features
    merged["total_3pool_surprise_mbbl"] = (
        merged["surprise_mbbl"].fillna(0.0)
        + merged["gasoline_surprise_mbbl"].fillna(0.0)
        + merged["distillate_surprise_mbbl"].fillna(0.0)
    )
    merged.loc[merged["surprise_mbbl"].isna(), "total_3pool_surprise_mbbl"] = np.nan

    merged["api_surprise_vs_fc_mbbl"] = merged["api_prior_actual_mbbl"] - merged["forecast_mbbl"]
    merged["eia_minus_api_mbbl"] = merged["actual_mbbl"] - merged["api_prior_actual_mbbl"]

    # Attach 1h intraday reactions for 2025 (and late Dec 2024)
    # Release is at 10:30 AM NY (14:30 UTC EDT or 15:30 UTC EST).
    # In Yahoo 1h futures bars, bar starting 10:00 NY covers 10:00-10:59 NY (open = 10:00 NY pre-release price, close = 11:00 NY +30m post-release!)
    wti_1h["dt_utc"] = pd.to_datetime(wti_1h["ts_utc"], utc=True)
    h_by_ts = wti_1h.set_index("dt_utc")

    r_30m, r_90m, r_4h, r_session_end, r_pre_2h = [], [], [], [], []
    for _, row in merged.iterrows():
        rel_utc = pd.Timestamp(row["release_utc"])
        # Floor to release hour (14:00/15:00 UTC for Wed 10:30 NY; 15:00/16:00 UTC for Thu 11:00 NY holiday releases)
        t_bar0 = rel_utc.floor("h")
        t_bar1 = t_bar0 + pd.Timedelta(hours=1)   # +1h bar close
        t_bar4 = t_bar0 + pd.Timedelta(hours=4)   # +4h bar close (post-NYMEX pit settle)
        t_bar6 = t_bar0 + pd.Timedelta(hours=6)   # +6h bar close (NY afternoon close)
        t_pre2 = t_bar0 - pd.Timedelta(hours=2)   # 2h prior to release hour

        if t_bar0 in h_by_ts.index:
            b0 = h_by_ts.loc[t_bar0]
            px_pre = float(b0["open"])
            px_30m = float(b0["close"])
            r_30m.append(round(((px_30m / px_pre) - 1.0) * 100.0, 4))

            r_90m.append(
                round(((float(h_by_ts.loc[t_bar1]["close"]) / px_pre) - 1.0) * 100.0, 4)
                if t_bar1 in h_by_ts.index else np.nan
            )
            r_4h.append(
                round(((float(h_by_ts.loc[t_bar4]["close"]) / px_pre) - 1.0) * 100.0, 4)
                if t_bar4 in h_by_ts.index else np.nan
            )
            r_session_end.append(
                round(((float(h_by_ts.loc[t_bar6]["close"]) / px_pre) - 1.0) * 100.0, 4)
                if t_bar6 in h_by_ts.index else np.nan
            )
            r_pre_2h.append(
                round(((px_pre / float(h_by_ts.loc[t_pre2]["open"])) - 1.0) * 100.0, 4)
                if t_pre2 in h_by_ts.index else np.nan
            )
        else:
            r_30m.append(np.nan)
            r_90m.append(np.nan)
            r_4h.append(np.nan)
            r_session_end.append(np.nan)
            r_pre_2h.append(np.nan)

    merged["wti_1h_post30m_pct"] = r_30m
    merged["wti_1h_post90m_pct"] = r_90m
    merged["wti_1h_post4h_pct"] = r_4h
    merged["wti_1h_post6h_pct"] = r_session_end
    merged["wti_1h_pre2h_pct"] = r_pre_2h

    # Save enriched master research dataset
    master_csv = DATA_DIR / "eia_wti_event_study_2023_2025.csv"
    merged.to_csv(master_csv, index=False)

    # -----------------------------------------------------------------------
    # Compute Statistical Findings
    # -----------------------------------------------------------------------
    report: dict[str, Any] = {}

    # 1. Dataset & Yearly Inventory Summary
    missing_fc_rows = merged[merged["forecast_mbbl"].isna()][["release_date", "actual_mbbl", "previous_mbbl"]].to_dict(orient="records")
    yearly_inv = {}
    for yr, g in merged.groupby("year"):
        s = g["surprise_mbbl"].dropna()
        yearly_inv[str(yr)] = {
            "releases": int(len(g)),
            "with_forecast": int(s.count()),
            "actual_mean_mbbl": round(float(g["actual_mbbl"].mean()), 3),
            "actual_sd_mbbl": round(float(g["actual_mbbl"].std()), 3),
            "forecast_mean_mbbl": round(float(g["forecast_mbbl"].mean()), 3),
            "surprise_mean_mbbl": round(float(s.mean()), 3),
            "surprise_sd_mbbl": round(float(s.std()), 3),
            "surprise_min_mbbl": round(float(s.min()), 3),
            "surprise_max_mbbl": round(float(s.max()), 3),
            "draws_count_actual": int((g["actual_mbbl"] < 0).sum()),
            "builds_count_actual": int((g["actual_mbbl"] > 0).sum()),
            "bullish_surprises_draw": int((s < 0).sum()),
            "bearish_surprises_build": int((s > 0).sum()),
            "mean_wti_price": round(float(g["close"].mean()), 2),
            "mean_cushing_level_mbbl": round(float(g["cushing_level_mbbl"].mean()), 2),
        }

    report["dataset_overview"] = {
        "period": f"{merged['release_date'].iloc[0]} to {merged['release_date'].iloc[-1]}",
        "total_releases": int(len(merged)),
        "wednesday_releases": int((merged["weekday_ny"] == "Wednesday").sum()),
        "thursday_holiday_releases": int((merged["weekday_ny"] == "Thursday").sum()),
        "other_weekday_releases": int((~merged["weekday_ny"].isin(["Wednesday", "Thursday"])).sum()),
        "missing_forecast_cases": missing_fc_rows,
        "by_year": yearly_inv,
    }

    # 2. Volatility / Microstructure Effect: EIA Day vs Non-EIA Trading Days (2023-2025)
    wti_23_25 = wti[(wti["date_ny"] >= "2023-01-01") & (wti["date_ny"] <= "2025-12-31")].copy()
    eia_dates = set(merged["release_date"])
    wti_23_25["is_eia_day"] = wti_23_25["date_ny"].isin(eia_dates)
    eia_days = wti_23_25[wti_23_25["is_eia_day"]]
    non_eia_days = wti_23_25[~wti_23_25["is_eia_day"]]

    t_rng, p_rng = stats.ttest_ind(eia_days["range_pct"].dropna(), non_eia_days["range_pct"].dropna(), equal_var=False)
    t_vol, p_vol = stats.ttest_ind(eia_days["volume"].dropna(), non_eia_days["volume"].dropna(), equal_var=False)

    report["volatility_and_volume_impact"] = {
        "eia_days_n": int(len(eia_days)),
        "non_eia_days_n": int(len(non_eia_days)),
        "eia_mean_intraday_range_pct": round(float(eia_days["range_pct"].mean()), 3),
        "non_eia_mean_intraday_range_pct": round(float(non_eia_days["range_pct"].mean()), 3),
        "range_t_stat": round(float(t_rng), 3),
        "range_p_val": round(float(p_rng), 4),
        "eia_mean_abs_ret_cc_pct": round(float(eia_days["ret_cc_pct"].abs().mean()), 3),
        "non_eia_mean_abs_ret_cc_pct": round(float(non_eia_days["ret_cc_pct"].abs().mean()), 3),
        "eia_mean_volume": int(eia_days["volume"].mean()),
        "non_eia_mean_volume": int(non_eia_days["volume"].mean()),
        "volume_lift_pct": round(float((eia_days["volume"].mean() / non_eia_days["volume"].mean() - 1.0) * 100.0), 2),
        "volume_p_val": round(float(p_vol), 4),
    }

    # 2b. Intraday 10:00 AM NY Release-Hour Volatility & Volume Spike (2025 1h bars)
    wti_1h_10am = wti_1h[(wti_1h["date_ny"] >= "2025-01-01") & (wti_1h["date_ny"] <= "2025-12-31") & (wti_1h["hour_ny"] == 10)].copy()
    wti_1h_10am["h_range_pct"] = ((wti_1h_10am["high"] - wti_1h_10am["low"]) / wti_1h_10am["open"]) * 100.0
    wti_1h_10am["is_eia_day"] = wti_1h_10am["date_ny"].isin(eia_dates)
    eia_10am = wti_1h_10am[wti_1h_10am["is_eia_day"]]
    noneia_10am = wti_1h_10am[~wti_1h_10am["is_eia_day"]]
    th_rng, ph_rng = stats.ttest_ind(eia_10am["h_range_pct"].dropna(), noneia_10am["h_range_pct"].dropna(), equal_var=False)
    th_vol, ph_vol = stats.ttest_ind(eia_10am["volume"].dropna(), noneia_10am["volume"].dropna(), equal_var=False)

    report["volatility_and_volume_impact"]["intraday_10am_ny_hour_2025"] = {
        "eia_10am_n": int(len(eia_10am)),
        "non_eia_10am_n": int(len(noneia_10am)),
        "eia_10am_mean_range_pct": round(float(eia_10am["h_range_pct"].mean()), 3),
        "non_eia_10am_mean_range_pct": round(float(noneia_10am["h_range_pct"].mean()), 3),
        "range_lift_pct": round(float((eia_10am["h_range_pct"].mean() / noneia_10am["h_range_pct"].mean() - 1.0) * 100.0), 1),
        "range_t_stat": round(float(th_rng), 3),
        "range_p_val": round(float(ph_rng), 4),
        "eia_10am_mean_volume": int(eia_10am["volume"].mean()),
        "non_eia_10am_mean_volume": int(noneia_10am["volume"].mean()),
        "volume_lift_pct": round(float((eia_10am["volume"].mean() / noneia_10am["volume"].mean() - 1.0) * 100.0), 1),
        "volume_t_stat": round(float(th_vol), 3),
        "volume_p_val": round(float(ph_vol), 4),
    }

    # 3. Core Bivariate Relationships across Windows (Surprise vs Returns)
    report["bivariate_surprise_vs_returns"] = {
        "1h_post30m_2025": pair_metrics(merged["surprise_mbbl"], merged["wti_1h_post30m_pct"]),
        "1h_post90m_2025": pair_metrics(merged["surprise_mbbl"], merged["wti_1h_post90m_pct"]),
        "1h_post4h_2025": pair_metrics(merged["surprise_mbbl"], merged["wti_1h_post4h_pct"]),
        "1h_post6h_2025": pair_metrics(merged["surprise_mbbl"], merged["wti_1h_post6h_pct"]),
        "uso_ny_session_0930_1600_2023_2025": pair_metrics(merged["surprise_mbbl"], merged["uso_ret_oc_pct"]),
        "wti_daily_open_to_close_2023_2025": pair_metrics(merged["surprise_mbbl"], merged["ret_oc_pct"]),
        "wti_daily_close_to_close_2023_2025": pair_metrics(merged["surprise_mbbl"], merged["ret_cc_pct"]),
        "wti_brent_spread_chg_1d_2023_2025": pair_metrics(merged["surprise_mbbl"], merged["spread_chg_1d"]),
        "wti_post_drift_fwd_1d": pair_metrics(merged["surprise_mbbl"], merged["fwd_1d_pct"]),
        "wti_post_drift_fwd_3d": pair_metrics(merged["surprise_mbbl"], merged["fwd_3d_pct"]),
        "wti_post_drift_fwd_5d": pair_metrics(merged["surprise_mbbl"], merged["fwd_5d_pct"]),
    }

    # Compare Naive Actual vs Forecast vs Surprise! (Proving market prices Surprise, NOT raw Actual!)
    report["actual_vs_surprise_comparison"] = {
        "raw_actual_vs_wti_oc": pair_metrics(merged["actual_mbbl"], merged["ret_oc_pct"]),
        "forecast_vs_wti_oc": pair_metrics(merged["forecast_mbbl"], merged["ret_oc_pct"]),
        "surprise_vs_wti_oc": pair_metrics(merged["surprise_mbbl"], merged["ret_oc_pct"]),
        "raw_actual_vs_1h_post30m_2025": pair_metrics(merged["actual_mbbl"], merged["wti_1h_post30m_pct"]),
        "surprise_vs_1h_post30m_2025": pair_metrics(merged["surprise_mbbl"], merged["wti_1h_post30m_pct"]),
        "total_3pool_surprise_vs_uso_oc": pair_metrics(merged["total_3pool_surprise_mbbl"], merged["uso_ret_oc_pct"]),
        "total_3pool_surprise_vs_1h_post30m_2025": pair_metrics(merged["total_3pool_surprise_mbbl"], merged["wti_1h_post30m_pct"]),
        "total_3pool_surprise_vs_1h_post4h_2025": pair_metrics(merged["total_3pool_surprise_mbbl"], merged["wti_1h_post4h_pct"]),
    }

    # 4. API Tuesday Whisper Effect & Residual EIA Shock
    report["api_whisper_effect"] = {
        "api_actual_vs_eia_actual": pair_metrics(merged["api_prior_actual_mbbl"], merged["actual_mbbl"]),
        "api_surprise_vs_pre_eia_uso_overnight": pair_metrics(merged["api_surprise_vs_fc_mbbl"], merged["uso_ret_ov_pct"]),
        "api_surprise_vs_wti_globex_overnight": pair_metrics(merged["api_surprise_vs_fc_mbbl"], merged["ret_ov_pct"]),
        "eia_minus_api_vs_uso_ny_session": pair_metrics(merged["eia_minus_api_mbbl"], merged["uso_ret_oc_pct"]),
        "eia_minus_api_vs_1h_post30m_2025": pair_metrics(merged["eia_minus_api_mbbl"], merged["wti_1h_post30m_pct"]),
    }

    # 5. Year-by-Year Evolution (2023 vs 2024 vs 2025)
    by_yr_rel = {}
    for yr, g in merged.groupby("year"):
        by_yr_rel[str(yr)] = {
            "surprise_vs_wti_oc": pair_metrics(g["surprise_mbbl"], g["ret_oc_pct"]),
            "surprise_vs_uso_oc": pair_metrics(g["surprise_mbbl"], g["uso_ret_oc_pct"]),
            "total_3pool_vs_uso_oc": pair_metrics(g["total_3pool_surprise_mbbl"], g["uso_ret_oc_pct"]),
            "cushing_chg_vs_uso_oc": pair_metrics(g["cushing_change_mbbl"], g["uso_ret_oc_pct"]),
        }
    report["yearly_sensitivity"] = by_yr_rel

    # 6. Multi-Factor "Full Barrel" OLS Regressions
    # Model A: USO NY Session (09:30 -> 16:00 NY, 2023-2025, N ~ 153)
    reg_cols = [
        "surprise_mbbl",
        "cushing_change_mbbl",
        "gasoline_surprise_mbbl",
        "distillate_surprise_mbbl",
        "dxy_ret_cc_pct",
    ]
    sub_a = merged.dropna(subset=reg_cols + ["uso_ret_oc_pct", "ret_oc_pct"]).copy()
    report["multifactor_ols_uso_ny_2023_2025"] = ols_summary(
        sub_a[reg_cols].to_numpy(dtype=float),
        sub_a["uso_ret_oc_pct"].to_numpy(dtype=float),
        reg_cols,
    )
    report["multifactor_ols_wti_oc_2023_2025"] = ols_summary(
        sub_a[reg_cols].to_numpy(dtype=float),
        sub_a["ret_oc_pct"].to_numpy(dtype=float),
        reg_cols,
    )

    # Model B: 1h Immediate Reaction (+30m and +90m, 2025)
    reg_1h_cols = [
        "surprise_mbbl",
        "cushing_change_mbbl",
        "gasoline_surprise_mbbl",
        "distillate_surprise_mbbl",
    ]
    sub_b = merged.dropna(subset=reg_1h_cols + ["wti_1h_post30m_pct", "wti_1h_post90m_pct"]).copy()
    report["multifactor_ols_wti_1h_post30m_2025"] = ols_summary(
        sub_b[reg_1h_cols].to_numpy(dtype=float),
        sub_b["wti_1h_post30m_pct"].to_numpy(dtype=float),
        reg_1h_cols,
    )
    report["multifactor_ols_wti_1h_post90m_2025"] = ols_summary(
        sub_b[reg_1h_cols].to_numpy(dtype=float),
        sub_b["wti_1h_post90m_pct"].to_numpy(dtype=float),
        reg_1h_cols,
    )

    # Model C: Separating API-Expected Surprise vs Fresh EIA-minus-API Shock
    sub_c = merged.dropna(subset=["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl", "uso_ret_oc_pct"]).copy()
    report["ols_api_vs_fresh_eia_shock_uso_ny"] = ols_summary(
        sub_c[["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl"]].to_numpy(dtype=float),
        sub_c["uso_ret_oc_pct"].to_numpy(dtype=float),
        ["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl"],
    )
    sub_c_1h = merged.dropna(subset=["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl", "wti_1h_post30m_pct"]).copy()
    report["ols_api_vs_fresh_eia_shock_1h_post30m"] = ols_summary(
        sub_c_1h[["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl"]].to_numpy(dtype=float),
        sub_c_1h["wti_1h_post30m_pct"].to_numpy(dtype=float),
        ["api_surprise_vs_fc_mbbl", "eia_minus_api_mbbl"],
    )

    # 7. Surprise Buckets (Asymmetry & Magnitude Thresholds)
    buckets = [
        ("large_draw_surprise (<= -3.0M)", merged["surprise_mbbl"] <= -3.0),
        ("mod_draw_surprise (-3.0M to -1.0M)", (merged["surprise_mbbl"] > -3.0) & (merged["surprise_mbbl"] <= -1.0)),
        ("inline_noise (-1.0M to +1.0M)", (merged["surprise_mbbl"] > -1.0) & (merged["surprise_mbbl"] < 1.0)),
        ("mod_build_surprise (+1.0M to +3.0M)", (merged["surprise_mbbl"] >= 1.0) & (merged["surprise_mbbl"] < 3.0)),
        ("large_build_surprise (>= +3.0M)", merged["surprise_mbbl"] >= 3.0),
    ]
    bucket_rows = []
    for label, cond in buckets:
        g = merged[cond]
        g_1h = g["wti_1h_post30m_pct"].dropna()
        bucket_rows.append(
            {
                "bucket": label,
                "n_2023_2025": int(len(g)),
                "mean_surprise_mbbl": round(float(g["surprise_mbbl"].mean()), 2) if len(g) else None,
                "wti_oc_mean_pct": round(float(g["ret_oc_pct"].mean()), 3) if len(g) else None,
                "wti_oc_median_pct": round(float(g["ret_oc_pct"].median()), 3) if len(g) else None,
                "wti_oc_pos_rate_pct": round(float((g["ret_oc_pct"] > 0).mean() * 100.0), 1) if len(g) else None,
                "uso_ny_mean_pct": round(float(g["uso_ret_oc_pct"].mean()), 3) if len(g) else None,
                "uso_ny_pos_rate_pct": round(float((g["uso_ret_oc_pct"] > 0).mean() * 100.0), 1) if len(g) else None,
                "wti_1h_post30m_mean_pct_2025": round(float(g_1h.mean()), 3) if len(g_1h) else None,
                "wti_1h_post30m_pos_rate_pct_2025": round(float((g_1h > 0).mean() * 100.0), 1) if len(g_1h) else None,
                "wti_fwd_3d_mean_pct": round(float(g["fwd_3d_pct"].mean()), 3) if len(g) else None,
            }
        )
    report["surprise_buckets"] = bucket_rows

    # 8. Theory of Storage / Scarcity Regime: Low Cushing Stocks (< 25M bbl) vs Ample (>= 25M bbl)
    tight_cush = merged[merged["cushing_level_mbbl"] < 25.0]
    ample_cush = merged[merged["cushing_level_mbbl"] >= 25.0]
    report["storage_scarcity_regime"] = {
        "cushing_tight_lt_25mbbl": {
            "mean_cushing_mbbl": round(float(tight_cush["cushing_level_mbbl"].mean()), 2),
            "headline_surprise_vs_uso_oc": pair_metrics(tight_cush["surprise_mbbl"], tight_cush["uso_ret_oc_pct"]),
            "cushing_chg_vs_uso_oc": pair_metrics(tight_cush["cushing_change_mbbl"], tight_cush["uso_ret_oc_pct"]),
            "total_3pool_vs_uso_oc": pair_metrics(tight_cush["total_3pool_surprise_mbbl"], tight_cush["uso_ret_oc_pct"]),
        },
        "cushing_ample_gte_25mbbl": {
            "mean_cushing_mbbl": round(float(ample_cush["cushing_level_mbbl"].mean()), 2),
            "headline_surprise_vs_uso_oc": pair_metrics(ample_cush["surprise_mbbl"], ample_cush["uso_ret_oc_pct"]),
            "cushing_chg_vs_uso_oc": pair_metrics(ample_cush["cushing_change_mbbl"], ample_cush["uso_ret_oc_pct"]),
            "total_3pool_vs_uso_oc": pair_metrics(ample_cush["total_3pool_surprise_mbbl"], ample_cush["uso_ret_oc_pct"]),
        },
    }

    # 9. Confluence Signal Test: When Crude Surprise AND Product Surprise AND Cushing all align!
    bull_all = merged[
        (merged["surprise_mbbl"] <= -1.0)
        & (merged["cushing_change_mbbl"] < 0)
        & ((merged["gasoline_surprise_mbbl"] + merged["distillate_surprise_mbbl"]) < 0)
    ]
    bear_all = merged[
        (merged["surprise_mbbl"] >= 1.0)
        & (merged["cushing_change_mbbl"] > 0)
        & ((merged["gasoline_surprise_mbbl"] + merged["distillate_surprise_mbbl"]) > 0)
    ]
    conflict = merged[
        ((merged["surprise_mbbl"] <= -1.0) & ((merged["gasoline_surprise_mbbl"] + merged["distillate_surprise_mbbl"]) > 2.0))
        | ((merged["surprise_mbbl"] >= 1.0) & ((merged["gasoline_surprise_mbbl"] + merged["distillate_surprise_mbbl"]) < -2.0))
    ]
    report["full_barrel_confluence"] = {
        "all_bullish_crude_cushing_products": {
            "n": int(len(bull_all)),
            "uso_ny_mean_pct": round(float(bull_all["uso_ret_oc_pct"].mean()), 3) if len(bull_all) else None,
            "uso_ny_win_rate_pct": round(float((bull_all["uso_ret_oc_pct"] > 0).mean() * 100.0), 1) if len(bull_all) else None,
            "wti_oc_mean_pct": round(float(bull_all["ret_oc_pct"].mean()), 3) if len(bull_all) else None,
            "wti_1h_post30m_mean_pct": round(float(bull_all["wti_1h_post30m_pct"].dropna().mean()), 3) if bull_all["wti_1h_post30m_pct"].notna().any() else None,
        },
        "all_bearish_crude_cushing_products": {
            "n": int(len(bear_all)),
            "uso_ny_mean_pct": round(float(bear_all["uso_ret_oc_pct"].mean()), 3) if len(bear_all) else None,
            "uso_ny_short_win_rate_pct": round(float((bear_all["uso_ret_oc_pct"] < 0).mean() * 100.0), 1) if len(bear_all) else None,
            "wti_oc_mean_pct": round(float(bear_all["ret_oc_pct"].mean()), 3) if len(bear_all) else None,
            "wti_1h_post30m_mean_pct": round(float(bear_all["wti_1h_post30m_pct"].dropna().mean()), 3) if bear_all["wti_1h_post30m_pct"].notna().any() else None,
        },
        "crude_vs_product_conflict": {
            "n": int(len(conflict)),
            "uso_ny_mean_pct": round(float(conflict["uso_ret_oc_pct"].mean()), 3) if len(conflict) else None,
            "uso_ny_abs_mean_pct": round(float(conflict["uso_ret_oc_pct"].abs().mean()), 3) if len(conflict) else None,
        },
    }

    # 10. Intraday Persistence vs Fade Check (2025 1h sample)
    sub_fade = merged.dropna(subset=["wti_1h_post30m_pct", "wti_1h_post4h_pct"]).copy()
    sub_fade["rem_30m_to_4h_pct"] = sub_fade["wti_1h_post4h_pct"] - sub_fade["wti_1h_post30m_pct"]
    big_init = sub_fade[sub_fade["wti_1h_post30m_pct"].abs() >= 0.40]
    same_sign = float((np.sign(big_init["wti_1h_post30m_pct"]) == np.sign(big_init["rem_30m_to_4h_pct"])).mean() * 100.0) if len(big_init) else None
    kept_gain = float((np.sign(big_init["wti_1h_post30m_pct"]) == np.sign(big_init["wti_1h_post4h_pct"])).mean() * 100.0) if len(big_init) else None

    report["intraday_persistence_vs_fade_2025"] = {
        "n_2025_1h": int(len(sub_fade)),
        "corr_30m_vs_subsequent_3_5h": pair_metrics(sub_fade["wti_1h_post30m_pct"], sub_fade["rem_30m_to_4h_pct"]),
        "big_30m_impulse_gte_40bps_n": int(len(big_init)),
        "continues_same_dir_next_3_5h_pct": round(same_sign, 1) if same_sign is not None else None,
        "holds_initial_sign_at_4h_pct": round(kept_gain, 1) if kept_gain is not None else None,
    }

    # 11. Top 8 Biggest Positive & Negative EIA Surprises (2023-2025) for Concrete Case Studies
    cols_case = [
        "release_date", "actual_mbbl", "forecast_mbbl", "surprise_mbbl",
        "cushing_change_mbbl", "gasoline_surprise_mbbl", "api_prior_actual_mbbl",
        "uso_ret_oc_pct", "ret_oc_pct", "wti_1h_post30m_pct",
    ]
    s_valid = merged.dropna(subset=["surprise_mbbl"])
    report["extreme_surprises"] = {
        "largest_draws": s_valid.nsmallest(6, "surprise_mbbl")[cols_case].to_dict(orient="records"),
        "largest_builds": s_valid.nlargest(6, "surprise_mbbl")[cols_case].to_dict(orient="records"),
    }

    out_json = DATA_DIR / "eia_wti_analysis_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
