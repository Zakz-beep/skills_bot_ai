#!/usr/bin/env python3
"""Deep-Dive Quantitative Research on CL (Crude Oil) + HO (Heating Oil) 1m Real-Volume Futures (2021-2026).

Covers 4 pillars:
1. Heating Oil Crack Spread (HO*42 - CL): Stationarity/Half-life, Lead-Lag (Daily/5m/1m), Walk-Forward Pair.
2. Next-Gen 4-Model HMM Comparison (Classic OHLC vs CL 1m+Vol vs CL+HO Crack vs 3d EMA Smoothed CL+HO, strict OOS 2025-2026).
3. Real-Volume Institutional VWAP & CL+HO Intraday Strategy Lab (1m Intra-bar SL/TP, IS vs OOS, net 2 bps).
4. Real-Volume Liquidity & Kyle's Lambda Illiquidity Profile (CL vs HO, 24h NY).

Writes exclusively to the artifact scratch directory; never touches the git repository.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parents[2] / "Data_market"
CL_PATH = DATA_DIR / "CRUDEOIL_futures_1m_2021-01-01_2026-12-05.parquet"
HO_PATH = DATA_DIR / "HEATINGOIL_futures_1m_2022-01-28_2026-12-05.parquet"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def perf_stats(rets: pd.Series, trades_count: int | None = None, periods_per_year: float = 252.0) -> dict[str, Any]:
    r = pd.Series(rets).dropna().astype(float)
    n = len(r)
    if n < 3:
        return {"n": int(n)}
    cum = (1.0 + r).cumprod()
    total_ret = float(cum.iloc[-1] - 1.0)
    years = max(n / periods_per_year, 1e-6)
    cagr = float(cum.iloc[-1] ** (1.0 / years) - 1.0) if cum.iloc[-1] > 0 else -1.0
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    ann_vol = float(sd * math.sqrt(periods_per_year))
    sharpe = float((mu / sd) * math.sqrt(periods_per_year)) if sd > 0 else 0.0
    peak = cum.cummax()
    dd = (cum / peak) - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    t_st, pv = stats.ttest_1samp(r.values, 0.0) if sd > 0 else (0.0, 1.0)
    nz = r[r != 0]
    wr = float((nz > 0).mean() * 100.0) if len(nz) > 0 else 0.0
    gains = float(nz[nz > 0].sum())
    losses = float(abs(nz[nz < 0].sum()))
    pf = float(gains / losses) if losses > 0 else (99.9 if gains > 0 else 0.0)
    return {
        "n": int(n),
        "trades": int(trades_count if trades_count is not None else len(nz)),
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(wr, 1),
        "profit_factor": round(pf, 2),
        "mean_bps": round(mu * 10000.0, 2),
        "t_stat": round(float(t_st), 2),
        "p_val": round(float(pv), 4),
    }


def safe_corr(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(df)
    if n < 10:
        return {"n": int(n)}
    pr, pp = stats.pearsonr(df["x"], df["y"])
    sr, sp = stats.spearmanr(df["x"], df["y"])
    return {
        "n": int(n),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 4),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": round(float(sp), 4),
    }


def load_futures_1m(path: Path, name: str) -> pd.DataFrame:
    print(f"[Load] Reading {name} 1m parquet...")
    df = pd.read_parquet(path)
    df["ts_utc"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("ts_utc").drop_duplicates("ts_utc").reset_index(drop=True)
    df["ts_ny"] = df["ts_utc"].dt.tz_convert("America/New_York")
    # Trading day rolls at 18:00 NY -> +6h shift
    ts_shift = df["ts_ny"] + pd.Timedelta(hours=6)
    df["trade_date"] = ts_shift.dt.strftime("%Y-%m-%d")
    df["date_ny"] = df["ts_ny"].dt.strftime("%Y-%m-%d")
    df["hour_ny"] = df["ts_ny"].dt.hour
    df["minute_ny"] = df["ts_ny"].dt.minute
    df["dow_ny"] = df["ts_ny"].dt.dayofweek
    return df


def build_cl_hf_daily(cl: pd.DataFrame) -> pd.DataFrame:
    """Build daily CL features from 5m resampled bars & real daily volume."""
    d5 = (
        cl.set_index("ts_utc")[["open", "high", "low", "close", "volume", "trade_date"]]
        .resample("5min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "trade_date": "last"})
        .dropna(subset=["close", "trade_date"])
    )
    d5["ts_utc"] = d5.index
    d5["dt_sec"] = d5["ts_utc"].diff().dt.total_seconds()
    d5["r5"] = np.log(d5["close"] / d5["close"].shift(1))
    d5["r5_clean"] = np.where((d5["dt_sec"] <= 600.0) & (d5["trade_date"] == d5["trade_date"].shift(1)), d5["r5"], np.nan)

    daily_cl = cl.groupby("trade_date").agg(
        cl_bars=("close", "size"),
        cl_open=("open", "first"),
        cl_high=("high", "max"),
        cl_low=("low", "min"),
        cl_close=("close", "last"),
        cl_volume=("volume", "sum"),
    )

    recs = []
    for td, grp in d5.groupby("trade_date"):
        r = grp["r5_clean"].dropna().values
        if len(r) < 30:
            continue
        rv_sq = float(np.sum(r ** 2))
        if rv_sq <= 1e-12:
            continue
        bv_sq = float((math.pi / 2.0) * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))) if len(r) > 1 else rv_sq
        jump_share = float(np.clip((rv_sq - bv_sq) / rv_sq, 0.0, 1.0))
        rv_pos = float(np.sum(r[r > 0] ** 2))
        rv_neg = float(np.sum(r[r < 0] ** 2))
        rs_skew = float((rv_pos - rv_neg) / rv_sq)
        rv_5m_ann = math.sqrt(252.0 * rv_sq)
        recs.append({
            "trade_date": td,
            "rv_5m_ann": rv_5m_ann,
            "log_rv_5m": math.log(max(rv_5m_ann, 1e-5)),
            "jump_share": jump_share,
            "rs_skew": rs_skew,
        })
    hf = pd.DataFrame(recs).set_index("trade_date")
    out = daily_cl.join(hf, how="inner")
    out = out[out["cl_bars"] >= 600].sort_index().copy()
    out["ret_cl"] = np.log(out["cl_close"] / out["cl_close"].shift(1))
    out["simple_ret_cl"] = out["cl_close"].pct_change()
    out["rv_20d_ann"] = out["ret_cl"].rolling(20).std() * math.sqrt(252.0)
    out["log_rv_20d"] = np.log(out["rv_20d_ann"].clip(lower=1e-5))
    out["trend_20d"] = np.log(out["cl_close"] / out["cl_close"].shift(20))
    out["log_vol"] = np.log(out["cl_volume"].clip(lower=1.0))
    out["real_vol_z"] = (out["log_vol"] - out["log_vol"].rolling(20).mean()) / out["log_vol"].rolling(20).std().replace(0, np.nan)
    return out.reset_index()


def build_ho_daily(ho: pd.DataFrame) -> pd.DataFrame:
    daily_ho = ho.groupby("trade_date").agg(
        ho_bars=("close", "size"),
        ho_open=("open", "first"),
        ho_close=("close", "last"),
        ho_volume=("volume", "sum"),
    )
    daily_ho = daily_ho[daily_ho["ho_bars"] >= 400].sort_index().copy()
    daily_ho["ret_ho"] = np.log(daily_ho["ho_close"] / daily_ho["ho_close"].shift(1))
    daily_ho["simple_ret_ho"] = daily_ho["ho_close"].pct_change()
    return daily_ho.reset_index()


def run_pillar_1(cl: pd.DataFrame, ho: pd.DataFrame, cl_d: pd.DataFrame, ho_d: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    print("[Pillar 1] Heating Oil Crack Spread Anatomy, Lead-Lag & Mean-Reversion Pair...")
    m = cl_d.merge(ho_d, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    m["crack_usd"] = m["ho_close"] * 42.0 - m["cl_close"]
    m["crack_ratio"] = (m["ho_close"] * 42.0) / m["cl_close"]
    m["crack_ma60"] = m["crack_usd"].rolling(60).mean()
    m["crack_sd60"] = m["crack_usd"].rolling(60).std()
    m["crack_z_60d"] = (m["crack_usd"] - m["crack_ma60"]) / m["crack_sd60"].replace(0, np.nan)
    m["crack_z_20d"] = (m["crack_usd"] - m["crack_usd"].rolling(20).mean()) / m["crack_usd"].rolling(20).std().replace(0, np.nan)
    m["crack_5d_chg"] = m["crack_usd"] - m["crack_usd"].shift(5)
    m["r_cl_5d"] = m["cl_close"].pct_change(5)
    m["r_ho_5d"] = m["ho_close"].pct_change(5)
    m["ho_minus_cl_5d"] = m["r_ho_5d"] - m["r_cl_5d"]

    m["cl_fwd_1d"] = m["cl_close"].shift(-1) / m["cl_close"] - 1.0
    m["cl_fwd_5d"] = m["cl_close"].shift(-5) / m["cl_close"] - 1.0
    m["cl_fwd_20d"] = m["cl_close"].shift(-20) / m["cl_close"] - 1.0
    m["next_ret_cl"] = m["simple_ret_cl"].shift(-1)
    m["next_rv_5m"] = m["rv_5m_ann"].shift(-1)

    # AR(1) & Dickey-Fuller t-stat on crack_usd (without statsmodels)
    c_series = m["crack_usd"].dropna().values
    x_lag = c_series[:-1]
    x_now = c_series[1:]
    dx = x_now - x_lag
    ar1_res = stats.linregress(x_lag, x_now)
    df_res = stats.linregress(x_lag, dx)
    ar1_phi = float(ar1_res.slope)
    df_t = float(df_res.slope / df_res.stderr) if df_res.stderr > 0 else 0.0
    half_life = (-math.log(2.0) / math.log(ar1_phi)) if 0.0 < ar1_phi < 1.0 else None

    # Intraday 1m and 5m cross-market lead-lag (compute pct_change BEFORE masking dt_sec)
    c1 = cl[["ts_utc", "close"]].rename(columns={"close": "c_cl"})
    h1 = ho[["ts_utc", "close"]].rename(columns={"close": "c_ho"})
    j1 = c1.merge(h1, on="ts_utc", how="inner").sort_values("ts_utc").reset_index(drop=True)
    j1["dt_sec"] = j1["ts_utc"].diff().dt.total_seconds()
    j1["r_cl"] = np.where(j1["dt_sec"] == 60.0, j1["c_cl"].pct_change(), np.nan)
    j1["r_ho"] = np.where(j1["dt_sec"] == 60.0, j1["c_ho"].pct_change(), np.nan)
    j1["r_cl_lag1"] = j1["r_cl"].shift(1)
    j1["r_ho_lag1"] = j1["r_ho"].shift(1)

    c5 = cl.set_index("ts_utc")[["close"]].resample("5min", label="left", closed="left").last().dropna().rename(columns={"close": "c_cl"})
    h5 = ho.set_index("ts_utc")[["close"]].resample("5min", label="left", closed="left").last().dropna().rename(columns={"close": "c_ho"})
    j5 = c5.join(h5, how="inner").sort_index().reset_index()
    j5["dt_sec"] = j5["ts_utc"].diff().dt.total_seconds()
    j5["r_cl"] = np.where(j5["dt_sec"] == 300.0, j5["c_cl"].pct_change(), np.nan)
    j5["r_ho"] = np.where(j5["dt_sec"] == 300.0, j5["c_ho"].pct_change(), np.nan)
    j5["r_cl_lag1"] = j5["r_cl"].shift(1)
    j5["r_ho_lag1"] = j5["r_ho"].shift(1)

    # Walk-Forward Crack Mean-Reversion Pair (+0.5 HO / -0.5 CL when crack_z_60d <= -1.5; reverse >= +1.5; exit |z|<0.25)
    pos = np.zeros(len(m), dtype=float)  # +1 means Long Crack (+0.5 HO - 0.5 CL), -1 Short Crack
    cur = 0.0
    z_vals = m["crack_z_60d"].values
    for i in range(len(m)):
        zv = z_vals[i]
        if np.isnan(zv):
            pos[i] = 0.0
            continue
        if cur == 0.0:
            if zv <= -1.5:
                cur = 1.0
            elif zv >= 1.5:
                cur = -1.0
        else:
            if abs(zv) < 0.25:
                cur = 0.0
        pos[i] = cur
    m["pair_pos"] = pd.Series(pos).shift(1).fillna(0.0)
    m["pair_turn"] = (m["pair_pos"] - m["pair_pos"].shift(1).fillna(0.0)).abs()
    m["pair_gross_ret"] = m["pair_pos"] * (0.5 * m["simple_ret_ho"] - 0.5 * m["simple_ret_cl"])
    # 4 bps per side transition (full turnover = 1 -> 4 bps)
    m["pair_net_ret"] = m["pair_gross_ret"] - 0.0004 * m["pair_turn"]

    m.to_csv(OUT_DIR / "cl_ho_daily_merged.csv", index=False)

    is_m = m[m["trade_date"] < "2024-01-01"]
    oos_m = m[m["trade_date"] >= "2024-01-01"]

    res = {
        "aligned_days": int(len(m)),
        "date_range": f"{m['trade_date'].iloc[0]} to {m['trade_date'].iloc[-1]}",
        "crack_usd_stats": {
            "current": round(float(m["crack_usd"].iloc[-1]), 2),
            "current_z_60d": round(float(m["crack_z_60d"].iloc[-1]), 2),
            "min": round(float(m["crack_usd"].min()), 2),
            "median": round(float(m["crack_usd"].median()), 2),
            "max": round(float(m["crack_usd"].max()), 2),
            "ar1_phi": round(ar1_phi, 4),
            "dickey_fuller_t": round(df_t, 2),
            "adf_5pct_crit": -2.86,
            "is_stationary_5pct": bool(df_t < -2.86),
            "half_life_days": round(half_life, 1) if half_life else None,
        },
        "daily_lead_lag": {
            "crack_5d_chg_vs_cl_fwd_1d": safe_corr(m["crack_5d_chg"], m["cl_fwd_1d"]),
            "crack_5d_chg_vs_cl_fwd_5d": safe_corr(m["crack_5d_chg"], m["cl_fwd_5d"]),
            "crack_5d_chg_vs_cl_fwd_20d": safe_corr(m["crack_5d_chg"], m["cl_fwd_20d"]),
            "ho_minus_cl_5d_vs_cl_fwd_5d": safe_corr(m["ho_minus_cl_5d"], m["cl_fwd_5d"]),
            "ho_minus_cl_5d_vs_cl_fwd_20d": safe_corr(m["ho_minus_cl_5d"], m["cl_fwd_20d"]),
        },
        "intraday_cross_market": {
            "1m_same_min_corr": safe_corr(j1["r_cl"], j1["r_ho"]),
            "1m_cl_leads_ho": safe_corr(j1["r_cl_lag1"], j1["r_ho"]),
            "1m_ho_leads_cl": safe_corr(j1["r_ho_lag1"], j1["r_cl"]),
            "5m_same_bar_corr": safe_corr(j5["r_cl"], j5["r_ho"]),
            "5m_cl_leads_ho": safe_corr(j5["r_cl_lag1"], j5["r_ho"]),
            "5m_ho_leads_cl": safe_corr(j5["r_ho_lag1"], j5["r_cl"]),
        },
        "crack_mean_reversion_pair_net_4bps": {
            "full_2022_2026": perf_stats(m["pair_net_ret"]),
            "is_2022_2023": perf_stats(is_m["pair_net_ret"]),
            "oos_2024_2026": perf_stats(oos_m["pair_net_ret"]),
        },
    }
    return res, m


def causal_forward_filter(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    log_lik = model._compute_log_likelihood(X)
    log_trans = np.log(np.maximum(model.transmat_, 1e-300))
    log_start = np.log(np.maximum(model.startprob_, 1e-300))
    T, K = log_lik.shape
    probs = np.zeros((T, K), dtype=float)
    lp = log_start + log_lik[0]
    lp -= logsumexp(lp)
    probs[0] = np.exp(lp)
    log_alpha = lp
    for t in range(1, T):
        log_pred = logsumexp(log_alpha[:, None] + log_trans, axis=0)
        lp = log_pred + log_lik[t]
        lp -= logsumexp(lp)
        probs[t] = np.exp(lp)
        log_alpha = lp
    return probs


def fit_best_hmm(X_train: np.ndarray, n_components: int = 4, seeds: tuple[int, ...] = (7, 17, 27, 42, 99)) -> GaussianHMM:
    best_model = None
    best_score = -np.inf
    for sd in seeds:
        m = GaussianHMM(
            n_components=n_components, covariance_type="diag", n_iter=300, tol=1e-4, min_covar=1e-2, random_state=sd
        )
        m.fit(X_train)
        sc = float(m.score(X_train))
        if sc > best_score:
            best_score = sc
            best_model = m
    assert best_model is not None
    return best_model


def eval_hmm_4model(
    df_all: pd.DataFrame,
    feat_cols: list[str],
    train_mask: pd.Series,
    oos_mask: pd.Series,
    vol_col: str,
    sort_by_col: str,
    model_name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(df_all.loc[train_mask, feat_cols].values), -5.0, 5.0)
    X_full = np.clip(scaler.transform(df_all[feat_cols].values), -5.0, 5.0)

    raw_model = fit_best_hmm(X_tr, n_components=4)
    raw_states_tr = causal_forward_filter(raw_model, X_tr).argmax(axis=1)
    tr_df = df_all.loc[train_mask].copy()
    tr_df["_raw_s"] = raw_states_tr
    order = tr_df.groupby("_raw_s")[sort_by_col].mean().sort_values().index.tolist()
    for k in range(4):
        if k not in order:
            order.append(k)

    transmat_sorted = raw_model.transmat_[np.ix_(order, order)]
    probs_full = causal_forward_filter(raw_model, X_full)[:, order]
    states_full = probs_full.argmax(axis=1)

    ev = df_all.copy()
    ev["state"] = states_full
    for k in range(4):
        ev[f"p_{k}"] = probs_full[:, k]

    tr_ev = ev[train_mask]
    state_mean_vol = np.array([
        float(tr_ev.loc[tr_ev["state"] == k, vol_col].mean()) if (tr_ev["state"] == k).any() else float(tr_ev[vol_col].mean())
        for k in range(4)
    ])

    oos = ev[oos_mask].copy()
    pred_vol = probs_full[oos_mask.values] @ state_mean_vol
    actual_vol = oos["next_rv_5m"].values
    r_vol, p_vol = stats.pearsonr(pred_vol, actual_vol)
    rho_vol, _ = stats.spearmanr(pred_vol, actual_vol)
    ss_res = np.sum((actual_vol - pred_vol) ** 2)
    ss_tot = np.sum((actual_vol - np.mean(actual_vol)) ** 2)
    r2_vol = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    pv2 = np.maximum(pred_vol ** 2, 1e-8)
    av2 = np.maximum(actual_vol ** 2, 1e-8)
    qlike = float(np.mean((av2 / pv2) - np.log(av2 / pv2) - 1.0))

    s0 = oos[oos["state"] == 0]
    s3 = oos[oos["state"] == 3]
    p_tail_s0 = float((s0["next_ret_cl"].abs() > 0.025).mean() * 100.0) if len(s0) else 0.0
    p_tail_s3 = float((s3["next_ret_cl"].abs() > 0.025).mean() * 100.0) if len(s3) else 0.0
    tail_sep = round(p_tail_s3 / max(p_tail_s0, 0.1), 2)

    switch_rate = float((oos["state"] != oos["state"].shift(1)).mean() * 100.0)
    diag_stay = float(np.mean(np.diag(transmat_sorted)) * 100.0)

    pos_map = {0: 1.0, 1: 1.0, 2: 0.35, 3: 0.0}
    pos = oos["state"].map(pos_map).astype(float)
    turn = (pos - pos.shift(1).fillna(0.0)).abs()
    # Futures transaction cost 2 bps
    strat_net = pos * oos["next_ret_cl"] - 0.0002 * turn
    bh_ret = oos["next_ret_cl"]

    profiles = []
    for k in range(4):
        sub = ev[ev["state"] == k]
        sub_oos = oos[oos["state"] == k]
        profiles.append({
            "state": k,
            "full_bars": int(len(sub)),
            "full_share_pct": round(len(sub) / len(ev) * 100.0, 1),
            "oos_bars": int(len(sub_oos)),
            "mean_ret_bps": round(float(sub["next_ret_cl"].mean() * 10000.0), 1) if len(sub) else 0.0,
            "mean_rv_5m_pct": round(float(sub["rv_5m_ann"].mean() * 100.0), 1) if len(sub) else 0.0,
            "mean_crack_z20": round(float(sub["crack_z_20d"].mean()), 2) if len(sub) else 0.0,
            "oos_tail_prob_pct": round(float((sub_oos["next_ret_cl"].abs() > 0.025).mean() * 100.0), 1) if len(sub_oos) else None,
        })

    ev["strat_net_ret"] = ev["state"].map(pos_map).astype(float) * ev["next_ret_cl"] - 0.0002 * (
        ev["state"].map(pos_map).diff().abs().fillna(0.0)
    )
    res = {
        "model": model_name,
        "train_n": int(train_mask.sum()),
        "oos_n": int(oos_mask.sum()),
        "oos_vol_forecast": {
            "pearson_r": round(float(r_vol), 3),
            "pearson_p": round(float(p_vol), 4),
            "spearman_rho": round(float(rho_vol), 3),
            "r2": round(float(r2_vol), 3),
            "qlike": round(qlike, 4),
        },
        "oos_tail_risk": {
            "state0_tail_prob_pct": round(p_tail_s0, 2),
            "state3_tail_prob_pct": round(p_tail_s3, 2),
            "separation_ratio": tail_sep,
        },
        "stability": {
            "train_avg_stay_prob_pct": round(diag_stay, 1),
            "oos_switch_rate_pct": round(switch_rate, 1),
        },
        "oos_risk_managed_long": perf_stats(strat_net),
        "oos_buy_hold_benchmark": perf_stats(bh_ret),
        "state_profiles": profiles,
    }
    return res, ev


def run_pillar_2(m_daily: pd.DataFrame) -> dict[str, Any]:
    print("[Pillar 2] Comparing 4 HMM Architectures on Aligned CL+HO Sample (OOS 2025-2026)...")
    d = m_daily.copy()
    # Causal 3-day EMA smoothing for Model 4
    d["ret_cl_ema3"] = d["ret_cl"].ewm(span=3, adjust=False).mean()
    d["log_rv_5m_ema3"] = d["log_rv_5m"].ewm(span=3, adjust=False).mean()
    d["rs_skew_ema3"] = d["rs_skew"].ewm(span=3, adjust=False).mean()
    d["real_vol_z_ema3"] = d["real_vol_z"].ewm(span=3, adjust=False).mean()

    req_cols = [
        "ret_cl", "log_rv_20d", "trend_20d", "log_rv_5m", "rs_skew", "jump_share",
        "real_vol_z", "crack_z_20d", "crack_5d_chg", "next_rv_5m", "next_ret_cl",
        "ret_cl_ema3", "log_rv_5m_ema3", "rs_skew_ema3", "real_vol_z_ema3",
    ]
    # Keep last row for live readout before dropping next_ret_cl NaN
    d_valid = d.dropna(subset=req_cols).reset_index(drop=True)
    tr_mask = d_valid["trade_date"] < "2025-01-01"
    oos_mask = d_valid["trade_date"] >= "2025-01-01"

    m1_res, ev1 = eval_hmm_4model(d_valid, ["ret_cl", "log_rv_20d", "trend_20d"], tr_mask, oos_mask, "rv_20d_ann", "rv_20d_ann", "Model_1_Classic_OHLC")
    m2_res, ev2 = eval_hmm_4model(d_valid, ["ret_cl", "log_rv_5m", "rs_skew", "jump_share", "real_vol_z"], tr_mask, oos_mask, "rv_5m_ann", "rv_5m_ann", "Model_2_CL_1m_RealVol")
    m3_res, ev3 = eval_hmm_4model(d_valid, ["ret_cl", "log_rv_5m", "rs_skew", "real_vol_z", "crack_z_20d", "crack_5d_chg"], tr_mask, oos_mask, "rv_5m_ann", "rv_5m_ann", "Model_3_CL_HO_Crack_1m")
    m4_res, ev4 = eval_hmm_4model(d_valid, ["ret_cl_ema3", "log_rv_5m_ema3", "rs_skew_ema3", "real_vol_z_ema3", "crack_z_20d", "crack_5d_chg"], tr_mask, oos_mask, "rv_5m_ann", "rv_5m_ann", "Model_4_Smoothed_CL_HO_EMA3")

    eq_df = pd.DataFrame({
        "trade_date": d_valid["trade_date"],
        "cl_close": d_valid["cl_close"],
        "next_ret_cl": d_valid["next_ret_cl"],
        "m1_ret": ev1["strat_net_ret"].values,
        "m2_ret": ev2["strat_net_ret"].values,
        "m3_ret": ev3["strat_net_ret"].values,
        "m4_ret": ev4["strat_net_ret"].values,
        "m3_state": ev3["state"].values,
        "m4_state": ev4["state"].values,
    })
    eq_df.to_csv(OUT_DIR / "hmm_4model_oos_comparison.csv", index=False)

    last = ev4.iloc[-1]
    last3 = ev3.iloc[-1]
    live = {
        "asof_trade_date": last["trade_date"],
        "cl_close": round(float(last["cl_close"]), 2),
        "ho_close": round(float(last["ho_close"]), 4),
        "crack_usd": round(float(last["crack_usd"]), 2),
        "crack_z_20d": round(float(last["crack_z_20d"]), 2),
        "model_3_state": int(last3["state"]),
        "model_3_probs": [round(float(last3[f"p_{k}"]), 3) for k in range(4)],
        "model_4_ema3_state": int(last["state"]),
        "model_4_ema3_probs": [round(float(last[f"p_{k}"]), 3) for k in range(4)],
        "rv_5m_ann_pct": round(float(last["rv_5m_ann"] * 100.0), 1),
        "real_vol_z": round(float(last["real_vol_z"]), 2),
    }

    return {
        "model_1_classic": m1_res,
        "model_2_cl_1m_realvol": m2_res,
        "model_3_cl_ho_crack": m3_res,
        "model_4_smoothed_cl_ho_ema3": m4_res,
        "live_latest": live,
    }


def sim_1m_trade(
    bars_h: np.ndarray,
    bars_l: np.ndarray,
    bars_c: np.ndarray,
    direction: int,
    entry_px: float,
    sl_px: float,
    tp_px: float,
    cost_rt: float = 0.0002,
) -> float:
    for i in range(len(bars_h)):
        hi, lo = float(bars_h[i]), float(bars_l[i])
        if direction == 1:
            if lo <= sl_px:
                return (sl_px / entry_px - 1.0) - cost_rt
            if hi >= tp_px:
                return (tp_px / entry_px - 1.0) - cost_rt
        else:
            if hi >= sl_px:
                return (1.0 - sl_px / entry_px) - cost_rt
            if lo <= tp_px:
                return (1.0 - tp_px / entry_px) - cost_rt
    exit_px = float(bars_c[-1])
    raw = (exit_px / entry_px - 1.0) if direction == 1 else (1.0 - exit_px / entry_px)
    return raw - cost_rt


def kalman_trend_series(closes: np.ndarray, q_level: float = 1e-4, q_vel: float = 1e-6, r_obs: float = 1e-2) -> np.ndarray:
    n = len(closes)
    vel = np.zeros(n, dtype=float)
    x = np.array([math.log(max(closes[0], 1e-6)), 0.0])
    P = np.eye(2) * 1.0
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.array([[q_level, 0.0], [0.0, q_vel]])
    for i in range(1, n):
        x_p = F @ x
        P_p = F @ P @ F.T + Q
        y = math.log(max(closes[i], 1e-6)) - float(x_p[0])
        S = float(P_p[0, 0]) + r_obs
        K = P_p[:, 0] / S
        x = x_p + (K * y)
        P = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P_p
        vel[i] = x[1]
    return vel


def run_pillar_3(cl: pd.DataFrame, ho: pd.DataFrame) -> dict[str, Any]:
    print("[Pillar 3] Real-Volume VWAP, Kalman+VWAP, HO-Confirmed Trend & EIA Volume Exhaustion...")
    # Causal 1h Kalman on CL
    h1 = (
        cl.set_index("ts_ny")[["open", "high", "low", "close"]]
        .resample("1h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna(subset=["close"])
    )
    h1["kal_vel"] = kalman_trend_series(h1["close"].values)
    h1_08 = h1[h1.index.hour == 8].copy()
    h1_08["date_ny"] = h1_08.index.strftime("%Y-%m-%d")
    kal_by_date = h1_08.set_index("date_ny")["kal_vel"].to_dict()

    # Session VWAP on CL (reset at trade_date 18:00 NY)
    c = cl.copy()
    c["tp"] = (c["high"] + c["low"] + c["close"]) / 3.0
    c["pv"] = c["tp"] * c["volume"]
    c["pv2"] = (c["tp"] ** 2) * c["volume"]
    c["cum_v"] = c.groupby("trade_date")["volume"].cumsum().clip(lower=1.0)
    c["cum_pv"] = c.groupby("trade_date")["pv"].cumsum()
    c["cum_pv2"] = c.groupby("trade_date")["pv2"].cumsum()
    c["vwap"] = c["cum_pv"] / c["cum_v"]
    var_v = np.maximum(c["cum_pv2"] / c["cum_v"] - c["vwap"] ** 2, 1e-8)
    c["vwap_sd"] = np.sqrt(var_v)
    c["m_day"] = c["hour_ny"] * 60 + c["minute_ny"]

    # Trailing 20d 10:30 NY Wednesday / weekday real volume average for RVOL at 10:30
    b_1030 = c[(c["m_day"] == 10 * 60 + 30) & (c["dow_ny"] < 5)].sort_values("date_ny").copy()
    b_1030["r_1030"] = b_1030["close"] / b_1030["open"] - 1.0
    b_1030["vol_ma20"] = b_1030["volume"].shift(1).rolling(20, min_periods=10).mean()
    b_1030["rvol_1030"] = b_1030["volume"] / b_1030["vol_ma20"]
    eia_trig_map = b_1030[b_1030["dow_ny"] == 2].set_index("date_ny")[["r_1030", "rvol_1030"]].to_dict("index")

    # Trailing 20d 09:00-09:59 NY volume baseline for RVOL
    vol_09 = c[(c["m_day"] >= 9 * 60) & (c["m_day"] <= 9 * 60 + 59) & (c["dow_ny"] < 5)].groupby("date_ny")["volume"].sum().sort_index()
    vol_09_ma20 = vol_09.shift(1).rolling(20, min_periods=10).mean()
    rvol_09_map = (vol_09 / vol_09_ma20).to_dict()

    # Precompute HO London session (03:00-08:59 NY) return by date_ny
    ho_wk = ho[ho["dow_ny"] < 5].copy()
    ho_wk["m_day"] = ho_wk["hour_ny"] * 60 + ho_wk["minute_ny"]
    ho_lon = ho_wk[(ho_wk["m_day"] >= 3 * 60) & (ho_wk["m_day"] <= 8 * 60 + 59)]
    ho_lon_ret = {}
    for d_ny, g in ho_lon.groupby("date_ny"):
        if len(g) >= 120:
            ho_lon_ret[d_ny] = float(g["close"].iloc[-1] / g["open"].iloc[0] - 1.0)

    wk = c[c["dow_ny"] < 5]
    recs = []
    for d_ny, grp in wk.groupby("date_ny"):
        g_lon = grp[(grp["m_day"] >= 3 * 60) & (grp["m_day"] <= 8 * 60 + 59)]
        g_ny1 = grp[(grp["m_day"] >= 9 * 60) & (grp["m_day"] <= 9 * 60 + 59)]
        g_post10 = grp[(grp["m_day"] >= 10 * 60) & (grp["m_day"] <= 14 * 60 + 25)]
        g_vwap_win = grp[(grp["m_day"] >= 9 * 60 + 30) & (grp["m_day"] <= 14 * 60 + 25)]
        g_ny_all = grp[(grp["m_day"] >= 9 * 60) & (grp["m_day"] <= 14 * 60 + 25)]
        g_eia_post = grp[(grp["m_day"] >= 10 * 60 + 31) & (grp["m_day"] <= 11 * 60 + 30)]

        if len(g_lon) < 200 or len(g_ny1) < 40 or len(g_post10) < 120 or len(g_vwap_win) < 150:
            continue

        # Strategy 1 & 2: Kalman-Divergent Fade & VWAP-Confirmed & RVOL-Confirmed
        r_kal = 0.0
        r_kal_vwap = 0.0
        r_kal_rvol = 0.0
        kv = kal_by_date.get(d_ny)
        ny1_ret = float(g_ny1["close"].iloc[-1] / g_ny1["open"].iloc[0] - 1.0)
        if kv is not None and abs(ny1_ret) >= 0.002 and ((kv > 0 and ny1_ret < 0) or (kv < 0 and ny1_ret > 0)):
            k_dir = 1 if kv > 0 else -1
            ent = float(g_post10["open"].iloc[0])
            vwap_10 = float(g_post10["vwap"].iloc[0])
            sl = ent * (1.0 - 0.012) if k_dir == 1 else ent * (1.0 + 0.012)
            tp = ent * (1.0 + 0.020) if k_dir == 1 else ent * (1.0 - 0.020)
            r_kal = sim_1m_trade(g_post10["high"].values, g_post10["low"].values, g_post10["close"].values, k_dir, ent, sl, tp)
            # VWAP confirms fade if entry is on the stretched side away from VWAP
            if (k_dir == 1 and ent < vwap_10) or (k_dir == -1 and ent > vwap_10):
                r_kal_vwap = r_kal
            rv09 = rvol_09_map.get(d_ny)
            if rv09 is not None and rv09 >= 1.0:
                r_kal_rvol = r_kal

        # Strategy 3: Pure Session VWAP +/- 2.0 SD Mean-Reversion (entry 09:30..12:30, TP=VWAP at entry, SL=1.0%)
        r_vwap_mr = 0.0
        vh = g_vwap_win["high"].values
        vl = g_vwap_win["low"].values
        vc = g_vwap_win["close"].values
        vm = g_vwap_win["m_day"].values
        v_mean = g_vwap_win["vwap"].values
        v_sd = g_vwap_win["vwap_sd"].values
        for idx in range(len(vc)):
            if vm[idx] > 12 * 60 + 30 or idx + 1 >= len(vc):
                break
            px = float(vc[idx])
            vw = float(v_mean[idx])
            sdv = float(v_sd[idx])
            if sdv <= 0 or abs(px - vw) / vw < 0.004:
                continue
            if px <= vw - 2.0 * sdv:
                r_vwap_mr = sim_1m_trade(vh[idx + 1:], vl[idx + 1:], vc[idx + 1:], 1, px, px * 0.99, vw)
                break
            if px >= vw + 2.0 * sdv:
                r_vwap_mr = sim_1m_trade(vh[idx + 1:], vl[idx + 1:], vc[idx + 1:], -1, px, px * 1.01, vw)
                break

        # Strategy 4: HO-Crack-Confirmed Intraday CL (03:00-08:59 NY HO - CL diff >= 0.35%)
        r_ho_mom = np.nan
        r_ho_rev = np.nan
        if d_ny in ho_lon_ret:
            r_ho_mom = 0.0
            r_ho_rev = 0.0
            cl_l_ret = float(g_lon["close"].iloc[-1] / g_lon["open"].iloc[0] - 1.0)
            diff_hc = ho_lon_ret[d_ny] - cl_l_ret
            if abs(diff_hc) >= 0.0035:
                hdir = 1 if diff_hc > 0 else -1
                ent4 = float(g_ny_all["open"].iloc[0])
                sl4 = ent4 * (1.0 - 0.012) if hdir == 1 else ent4 * (1.0 + 0.012)
                tp4 = ent4 * (1.0 + 0.020) if hdir == 1 else ent4 * (1.0 - 0.020)
                r_ho_mom = sim_1m_trade(g_ny_all["high"].values, g_ny_all["low"].values, g_ny_all["close"].values, hdir, ent4, sl4, tp4)
                rdir = -hdir
                sl4r = ent4 * (1.0 - 0.012) if rdir == 1 else ent4 * (1.0 + 0.012)
                tp4r = ent4 * (1.0 + 0.020) if rdir == 1 else ent4 * (1.0 - 0.020)
                r_ho_rev = sim_1m_trade(g_ny_all["high"].values, g_ny_all["low"].values, g_ny_all["close"].values, rdir, ent4, sl4r, tp4r)

        # Strategy 5: EIA 10:30 NY Real-Volume Exhaustion Fade (10:31 -> 11:30 NY, RVOL>=2.0 & |1m ret|>=0.25%)
        r_eia_fade = 0.0
        et = eia_trig_map.get(d_ny)
        if et is not None and len(g_eia_post) >= 40:
            r30 = et["r_1030"]
            rv30 = et["rvol_1030"]
            if pd.notna(rv30) and rv30 >= 2.0 and abs(r30) >= 0.0025:
                fdir = -1 if r30 > 0 else 1
                ent5 = float(g_eia_post["open"].iloc[0])
                sl5 = ent5 * (1.0 - 0.008) if fdir == 1 else ent5 * (1.0 + 0.008)
                tp5 = ent5 * (1.0 + 0.012) if fdir == 1 else ent5 * (1.0 - 0.012)
                r_eia_fade = sim_1m_trade(g_eia_post["high"].values, g_eia_post["low"].values, g_eia_post["close"].values, fdir, ent5, sl5, tp5)

        recs.append({
            "date_ny": d_ny,
            "kalman_fade_cl": r_kal,
            "kalman_fade_vwap": r_kal_vwap,
            "kalman_fade_rvol": r_kal_rvol,
            "pure_vwap_mr": r_vwap_mr,
            "ho_crack_cl_mom": r_ho_mom,
            "ho_crack_cl_rev": r_ho_rev,
            "eia_vol_exhaustion_fade": r_eia_fade,
        })

    sdf = pd.DataFrame(recs).sort_values("date_ny").reset_index(drop=True)
    sdf.to_csv(OUT_DIR / "cl_ho_intraday_strategies.csv", index=False)

    def eval_splits(col: str, is_end: str = "2024-01-01") -> dict[str, Any]:
        sub = sdf.dropna(subset=[col])
        is_f = sub[sub["date_ny"] < is_end]
        oos_f = sub[sub["date_ny"] >= is_end]
        return {
            "full": perf_stats(sub[col]),
            "is": perf_stats(is_f[col]),
            "oos_2024_2026": perf_stats(oos_f[col]),
        }

    return {
        "kalman_divergent_fade_cl_2bps": eval_splits("kalman_fade_cl"),
        "kalman_fade_plus_vwap_2bps": eval_splits("kalman_fade_vwap"),
        "kalman_fade_plus_rvol_2bps": eval_splits("kalman_fade_rvol"),
        "pure_session_vwap_mr_2bps": eval_splits("pure_vwap_mr"),
        "ho_crack_confirmed_cl_mom_2022_2026": eval_splits("ho_crack_cl_mom"),
        "ho_crack_confirmed_cl_rev_2022_2026": eval_splits("ho_crack_cl_rev"),
        "eia_1031_vol_exhaustion_fade_2bps": eval_splits("eia_vol_exhaustion_fade"),
    }


def run_pillar_4(cl: pd.DataFrame, ho: pd.DataFrame) -> dict[str, Any]:
    print("[Pillar 4] Real-Volume Liquidity & Kyle's Lambda Illiquidity (CL vs HO)...")
    def hourly_liq(df_in: pd.DataFrame, label: str) -> list[dict[str, Any]]:
        d = df_in.copy()
        d["dt_sec"] = d["ts_utc"].diff().dt.total_seconds()
        d["r1m_bps"] = np.where(d["dt_sec"] == 60.0, d["close"].pct_change().abs() * 10000.0, np.nan)
        d["kyle_lambda_100"] = (d["r1m_bps"] / d["volume"].clip(lower=1.0)) * 100.0
        tot_vol = float(d["volume"].sum())
        rows = []
        for hr, grp in d.groupby("hour_ny"):
            if hr == 17 or len(grp) < 1000:
                continue
            rows.append({
                "hour_ny": int(hr),
                f"{label}_mean_vol": round(float(grp["volume"].mean()), 1),
                f"{label}_vol_share_pct": round(float(grp["volume"].sum() / tot_vol * 100.0), 2),
                f"{label}_kyle_lambda_per100": round(float(grp["kyle_lambda_100"].median()), 3),
            })
        return rows

    cl_l = pd.DataFrame(hourly_liq(cl, "cl"))
    ho_l = pd.DataFrame(hourly_liq(ho, "ho"))
    liq = cl_l.merge(ho_l, on="hour_ny", how="inner").sort_values("hour_ny").reset_index(drop=True)
    liq.to_csv(OUT_DIR / "cl_ho_24h_liquidity.csv", index=False)
    return {
        "hourly_liquidity_cl_vs_ho": liq.to_dict(orient="records"),
        "cl_peak_vol_hour": int(liq.loc[liq["cl_mean_vol"].idxmax(), "hour_ny"]),
        "ho_peak_vol_hour": int(liq.loc[liq["ho_mean_vol"].idxmax(), "hour_ny"]),
        "cl_cheapest_exec_hour": int(liq.loc[liq["cl_kyle_lambda_per100"].idxmin(), "hour_ny"]),
        "ho_cheapest_exec_hour": int(liq.loc[liq["ho_kyle_lambda_per100"].idxmin(), "hour_ny"]),
    }


def main() -> None:
    cl = load_futures_1m(CL_PATH, "CRUDEOIL_CL")
    ho = load_futures_1m(HO_PATH, "HEATINGOIL_HO")
    cl_d = build_cl_hf_daily(cl)
    ho_d = build_ho_daily(ho)

    p1, m_daily = run_pillar_1(cl, ho, cl_d, ho_d)
    p2 = run_pillar_2(m_daily)
    p3 = run_pillar_3(cl, ho)
    p4 = run_pillar_4(cl, ho)

    results = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "cl_rows": int(len(cl)),
        "ho_rows": int(len(ho)),
        "pillar_1_crack_spread_and_lead_lag": p1,
        "pillar_2_hmm_4model_upgrade": p2,
        "pillar_3_real_vol_vwap_strategies": p3,
        "pillar_4_liquidity_kyle_lambda": p4,
    }
    out_json = OUT_DIR / "cl_ho_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done! Saved full JSON to {out_json}")


if __name__ == "__main__":
    main()
