"""SPX Unified Regime Engine (SURE) CLI for AI agents (Hermes / MCP / Antigravity).

100% read-only, zero external ML dependencies (uses pure NumPy/SciPy, closed-form Ridge,
`oil_hmm_cli.GaussianHMM`, online Student-t BOCPD, and 5-seed Tabular Q-Learning).

Subcommands:
- `regime`: Live/local causal 5-regime state (R0..R4), risk gauge (HAR-RV+VIX, BOCPD cp5d),
            and SURE-CoreSat-70/30 + 50/50 target equity weights.
- `backtest`: Strictly causal expanding walk-forward backtest (supports --tc-bps, --purge,
              --lag-us10y, --exec-delay, and --blend).
- `policy`: Latest refit's 12-state 5-seed Tabular Q-Learning policy table.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import special

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from oil_hmm_cli import GaussianHMM  # noqa: E402

YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}

ACTIONS = np.array([0.0, 0.5, 1.0, 1.3], dtype=float)
VOL_NAMES = {0: "LowVol", 1: "MidVol", 2: "HighVol"}
TREND_NAMES = {0: "Trend-", 1: "Trend+"}
RATE_NAMES = {0: "RateCalm", 1: "RateSurge"}
STATE_LABELS = {
    vt * 4 + tr * 2 + rs: f"S{vt * 4 + tr * 2 + rs:02d}: {VOL_NAMES[vt]} | {TREND_NAMES[tr]} | {RATE_NAMES[rs]}"
    for vt in (0, 1, 2)
    for tr in (0, 1)
    for rs in (0, 1)
}
REGIME_META = {
    0: {"code": "R0", "name": "CALM_EXPANSION"},
    1: {"code": "R1", "name": "TRANSITIONAL"},
    2: {"code": "R2", "name": "BREAK_WATCH"},
    3: {"code": "R3", "name": "RATE_SHOCK"},
    4: {"code": "R4", "name": "CRISIS_STRESS"},
}


# ---------------------------------------------------------------------------
# Data Loaders (Live Yahoo Finance v8 & Local Data_market/Equitas Parquets)
# ---------------------------------------------------------------------------


def _fetch_yf_daily(symbol: str, range_str: str = "5y") -> pd.DataFrame:
    resp = requests.get(
        YF_CHART_URL.format(symbol=symbol),
        params={"range": range_str, "interval": "1d", "includePrePost": "false"},
        headers=YF_HEADERS,
        timeout=25.0,
    )
    resp.raise_for_status()
    data = resp.json()
    chart = data.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo Finance error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"No Yahoo Finance data for {symbol} (range={range_str}).")
    r0 = results[0]
    stamps = r0.get("timestamp") or []
    q = ((r0.get("indicators") or {}).get("quote") or [{}])[0]

    rows = []
    for i, ts in enumerate(stamps):
        o = (q.get("open") or [None])[i]
        h = (q.get("high") or [None])[i]
        l = (q.get("low") or [None])[i]
        c = (q.get("close") or [None])[i]
        v = (q.get("volume") or [0])[i]
        if c is None or float(c) <= 0:
            continue
        o_f = float(c if o is None or float(o) <= 0 else o)
        h_f = float(c if h is None or float(h) <= 0 else h)
        l_f = float(c if l is None or float(l) <= 0 else l)
        c_f = float(c)
        if l_f > h_f:
            l_f, h_f = min(l_f, h_f), max(l_f, h_f)
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append({"date_ny": dt, "open": o_f, "high": h_f, "low": l_f, "close": c_f, "volume": float(v or 0.0)})

    df = pd.DataFrame(rows).drop_duplicates(subset=["date_ny"]).sort_values("date_ny").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Zero valid daily bars parsed for {symbol}.")
    return df


def _finalize_panel_features(df: pd.DataFrame, act_series: pd.Series) -> pd.DataFrame:
    df = df.sort_values("date_ny").reset_index(drop=True)
    df["ret_spx"] = np.log(df["spx_close"] / df["spx_close"].shift(1))
    df["simple_ret"] = df["spx_close"].pct_change()
    df["trend_20d"] = np.log(df["spx_close"] / df["spx_close"].shift(20))
    log_act = np.log(np.maximum(act_series.values.astype(float), 1.0))
    act_s = pd.Series(log_act, index=df.index)
    act_sd = act_s.rolling(20).std().replace(0.0, np.nan)
    df["act_z"] = ((act_s - act_s.rolling(20).mean()) / act_sd).fillna(0.0)
    df["log_rv"] = np.log(np.maximum(df["rv_ann"].values.astype(float), 1e-4))
    df["har_1d"] = df["log_rv"]
    df["har_5d"] = df["log_rv"].rolling(5).mean()
    df["har_22d"] = df["log_rv"].rolling(22).mean()
    df["vix_dec"] = df["vix_close"] / 100.0
    df["vrp"] = df["vix_dec"] - df["rv_ann"]
    df["next_rv"] = df["rv_ann"].shift(-1)
    df["next_ret_spx"] = df["simple_ret"].shift(-1)
    return df


def fetch_live_spx_panel(range_str: str = "5y") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch live daily ^GSPC, ^VIX, and ^TNX via Yahoo Finance v8 (zero external ML/yf deps)."""
    spx = _fetch_yf_daily("^GSPC", range_str=range_str)
    vix = _fetch_yf_daily("^VIX", range_str=range_str)[["date_ny", "close"]].rename(columns={"close": "vix_close"})
    tnx = _fetch_yf_daily("^TNX", range_str=range_str)[["date_ny", "close"]].rename(columns={"close": "us10y_close"})

    if float(tnx["us10y_close"].median()) > 20.0:
        tnx["us10y_close"] = tnx["us10y_close"] / 10.0
    tnx["dt_key"] = pd.to_datetime(tnx["date_ny"]).astype("datetime64[ns]")
    tnx["us10y_chg_20d"] = tnx["us10y_close"] - tnx["us10y_close"].shift(20)

    spx["spx_close"] = spx["close"]
    ret_tmp = np.log(spx["spx_close"] / spx["spx_close"].shift(1)).fillna(0.0).abs()
    hl_log = np.log(np.maximum(spx["high"] / np.maximum(spx["low"], 1e-8), 1.0))
    park_var = 252.0 * (hl_log ** 2) / (4.0 * math.log(2.0))
    fallback_var = 252.0 * (ret_tmp ** 2)
    spx["rv_ann"] = np.sqrt(np.where(hl_log > 1e-6, park_var, fallback_var)).clip(min=1e-4)

    hl_span = spx["high"] - spx["low"]
    spx["rs_skew"] = np.where(hl_span > 1e-8, (spx["close"] - spx["open"]) / hl_span, 0.0).clip(-1.0, 1.0)
    spx["dt_key"] = pd.to_datetime(spx["date_ny"]).astype("datetime64[ns]")

    df = pd.merge_asof(
        spx.sort_values("dt_key"),
        tnx[["dt_key", "us10y_close", "us10y_chg_20d"]].dropna().sort_values("dt_key"),
        on="dt_key",
        direction="backward",
    )
    df = df.merge(vix, on="date_ny", how="left")
    df = _finalize_panel_features(df, df["volume"])

    req = ["ret_spx", "rv_ann", "log_rv", "rs_skew", "trend_20d", "har_1d", "har_5d", "har_22d", "us10y_close", "us10y_chg_20d"]
    df = df.dropna(subset=req).sort_values("date_ny").reset_index(drop=True)
    prov = {
        "source": "yahoo_finance_v8_live",
        "rv_method": "parkinson_daily_range_proxy",
        "vix_non_null_bars": int(df["vix_close"].notna().sum()),
        "total_bars": int(len(df)),
    }
    return df, prov


def load_local_equitas_panel(data_dir: str | Path = "Data_market/Equitas") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load exact 30m SPX/VIX + daily US10Y parquets from Data_market/Equitas."""
    base = Path(data_dir)
    if not base.is_absolute():
        base = Path(_ROOT) / base
    if not base.exists():
        raise FileNotFoundError(f"Equitas parquet directory not found: {base}")

    spx_files = sorted(base.glob("SPX_indices_30m_*.parquet"))
    vix_files = sorted(base.glob("VIX_indices_30m_*.parquet"))
    y10_files = sorted(base.glob("US10Y_bond_yields_*.parquet"))
    if not spx_files or not y10_files:
        raise FileNotFoundError(f"Missing SPX or US10Y parquet files in {base}")

    spx = pd.read_parquet(spx_files[-1])
    spx["ts_utc"] = pd.to_datetime(spx["time"], utc=True)
    spx = spx.sort_values("ts_utc").drop_duplicates("ts_utc").reset_index(drop=True)
    spx["ts_ny"] = spx["ts_utc"].dt.tz_convert("America/New_York")
    spx["date_ny"] = spx["ts_ny"].dt.strftime("%Y-%m-%d")
    spx["dt_sec"] = spx["ts_utc"].diff().dt.total_seconds()
    spx["r30"] = np.log(spx["close"] / spx["close"].shift(1))
    spx["r30_clean"] = np.where((spx["dt_sec"] <= 3600.0) & (spx["date_ny"] == spx["date_ny"].shift(1)), spx["r30"], np.nan)

    recs = []
    for d_str, grp in spx.groupby("date_ny"):
        r = grp["r30_clean"].dropna().values
        if len(r) < 6:
            continue
        rv_sq = float(np.sum(r ** 2))
        if rv_sq <= 1e-12:
            continue
        rv_pos = float(np.sum(r[r > 0] ** 2))
        rv_neg = float(np.sum(r[r < 0] ** 2))
        rv_ann = math.sqrt(252.0 * rv_sq)
        recs.append(
            {
                "date_ny": d_str,
                "spx_close": float(grp["close"].iloc[-1]),
                "daily_trades": float(grp["trades"].sum()),
                "rv_ann": rv_ann,
                "rs_skew": (rv_pos - rv_neg) / rv_sq,
            }
        )
    df = pd.DataFrame(recs).sort_values("date_ny").reset_index(drop=True)
    df["dt_key"] = pd.to_datetime(df["date_ny"]).astype("datetime64[ns]")

    y10 = pd.read_parquet(y10_files[-1]).sort_values("date")
    y10["dt_key"] = pd.to_datetime(y10["date"]).astype("datetime64[ns]")
    y10["us10y_close"] = pd.to_numeric(y10["close"], errors="coerce")
    y10["us10y_chg_20d"] = y10["us10y_close"] - y10["us10y_close"].shift(20)
    df = pd.merge_asof(
        df.sort_values("dt_key"),
        y10[["dt_key", "us10y_close", "us10y_chg_20d"]].dropna().sort_values("dt_key"),
        on="dt_key",
        direction="backward",
    )

    if vix_files:
        vix = pd.read_parquet(vix_files[-1])
        vix["ts_utc"] = pd.to_datetime(vix["time"], utc=True)
        vix = vix.sort_values("ts_utc").drop_duplicates("ts_utc")
        vix["date_ny"] = vix["ts_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        vd = vix.groupby("date_ny")["close"].last().rename("vix_close").reset_index()
        df = df.merge(vd, on="date_ny", how="left")
    else:
        df["vix_close"] = np.nan

    df = _finalize_panel_features(df, df["daily_trades"])
    req = ["ret_spx", "rv_ann", "log_rv", "rs_skew", "trend_20d", "har_1d", "har_5d", "har_22d", "us10y_close", "us10y_chg_20d"]
    df = df.dropna(subset=req).sort_values("date_ny").reset_index(drop=True)
    prov = {
        "source": "local_equitas_30m_parquets",
        "rv_method": "realized_30m_intraday_sum_sq",
        "vix_non_null_bars": int(df["vix_close"].notna().sum()),
        "total_bars": int(len(df)),
    }
    return df, prov


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Quant Engines (Zero sklearn / hmmlearn)
# ---------------------------------------------------------------------------


def run_bocpd_expanding(
    df: pd.DataFrame,
    hazard_lam: float = 20.0,
    kappa0: float = 1.0,
    alpha0: float = 2.0,
    R_max: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal expanding-standardization Student-t BOCPD (Adams & MacKay 2007)."""
    T = len(df)
    lrv = df["log_rv"].values.astype(float)
    rspx = df["ret_spx"].values.astype(float)
    ychg = df["us10y_chg_20d"].values.astype(float)

    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    mu = np.zeros((1, 3), dtype=float)
    beta = np.full((1, 3), alpha0 * 1.0, dtype=float)
    log_R = np.array([0.0], dtype=float)

    log_h = math.log(1.0 / hazard_lam)
    log_1mh = math.log(1.0 - 1.0 / hazard_lam)

    pred_vol = np.zeros(T, dtype=float)
    cp_prob_5d = np.zeros(T, dtype=float)

    init_n = min(20, max(5, T // 10))
    for t in range(T):
        ref_end = init_n if t < init_n else t
        lrv_mu = float(np.mean(lrv[:ref_end]))
        lrv_sd = max(float(np.std(lrv[:ref_end], ddof=1)), 1e-6)
        r_mu = float(np.mean(rspx[:ref_end]))
        r_sd = max(float(np.std(rspx[:ref_end], ddof=1)), 1e-6)
        y_mu = float(np.mean(ychg[:ref_end]))
        y_sd = max(float(np.std(ychg[:ref_end], ddof=1)), 1e-6)

        y = np.array(
            [
                float(np.clip((lrv[t] - lrv_mu) / lrv_sd, -5.0, 5.0)),
                float(np.clip((rspx[t] - r_mu) / r_sd, -5.0, 5.0)),
                float(np.clip((ychg[t] - y_mu) / y_sd, -5.0, 5.0)),
            ],
            dtype=float,
        )

        df_v = 2.0 * alpha[:, None]
        scale2 = beta * (kappa[:, None] + 1.0) / (alpha[:, None] * kappa[:, None])
        diff2 = (y[None, :] - mu) ** 2
        c0 = special.gammaln(0.5 * (df_v + 1.0)) - special.gammaln(0.5 * df_v) - 0.5 * np.log(df_v * math.pi * scale2)
        log_pred = np.sum(c0 - 0.5 * (df_v + 1.0) * np.log1p(diff2 / (df_v * scale2)), axis=1)

        log_growth = log_R + log_pred + log_1mh
        log_cp = special.logsumexp(log_R + log_pred) + log_h
        log_R_new = np.concatenate([[log_cp], log_growth])
        log_R_new -= special.logsumexp(log_R_new)
        if len(log_R_new) > R_max:
            log_R_new = log_R_new[:R_max]
            log_R_new -= special.logsumexp(log_R_new)

        kappa_new = kappa + 1.0
        alpha_new = alpha + 0.5
        mu_new = (kappa[:, None] * mu + y[None, :]) / kappa_new[:, None]
        beta_new = beta + 0.5 * (kappa[:, None] / kappa_new[:, None]) * ((y[None, :] - mu) ** 2)

        kappa = np.concatenate([[kappa0], kappa_new])[:R_max]
        alpha = np.concatenate([[alpha0], alpha_new])[:R_max]
        mu = np.vstack([np.zeros((1, 3)), mu_new])[:R_max]
        beta = np.vstack([np.full((1, 3), alpha0 * 1.0), beta_new])[:R_max]
        log_R = log_R_new

        R_prob = np.exp(log_R)
        pred_lrv_z = float(np.sum(R_prob * mu[:, 0]))
        pred_vol[t] = float(np.clip(math.exp(lrv_mu + lrv_sd * pred_lrv_z), 0.03, 1.5))
        cp_prob_5d[t] = float(np.sum(R_prob[: min(6, len(R_prob))]))

    return pred_vol, cp_prob_5d


def solve_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, float]:
    """Closed-form Ridge regression with intercept."""
    x_mu = np.mean(X, axis=0)
    y_mu = float(np.mean(y))
    Xc = X - x_mu
    yc = y - y_mu
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    coef = np.linalg.solve(A, Xc.T @ yc)
    intercept = y_mu - float(x_mu @ coef)
    return coef, intercept


def train_q_fast(
    st_tr: np.ndarray,
    ret_tr: np.ndarray,
    gamma: float = 0.5,
    lam: float = 2.0,
    tc_bps: float = 2.0,
    seed: int = 42,
    episodes: int = 200,
) -> np.ndarray:
    """Fast Tabular Q-Learning trainer over 12 discrete macro states."""
    n_tr = len(st_tr)
    n_steps = max(n_tr - 1, 1)
    rng = np.random.default_rng(seed)
    r_floats = rng.random((episodes, n_steps))
    r_ints = rng.integers(4, size=(episodes, n_steps))

    Q = [[0.0, 0.0, 0.0, 0.0] for _ in range(12)]
    acts = (0.0, 0.5, 1.0, 1.3)
    st_l = st_tr.tolist()
    ret_l = ret_tr.tolist()
    tc = tc_bps / 10000.0

    for ep in range(episodes):
        eps = max(0.05, 0.4 * (1.0 - ep / float(episodes)))
        lr = max(0.02, 0.15 * (1.0 - ep / float(episodes)))
        prev_a = 1.0
        rf_ep = r_floats[ep]
        ri_ep = r_ints[ep]
        for i in range(n_tr - 1):
            s = st_l[i]
            q_s = Q[s]
            if rf_ep[i] < eps:
                ai = int(ri_ep[i])
            else:
                ai = 0
                best_q = q_s[0]
                if q_s[1] > best_q:
                    best_q, ai = q_s[1], 1
                if q_s[2] > best_q:
                    best_q, ai = q_s[2], 2
                if q_s[3] > best_q:
                    ai = 3
            a = acts[ai]
            r_i = ret_l[i]
            diff = a - prev_a if a >= prev_a else prev_a - a
            r_net = a * r_i - tc * diff
            ar = a * r_i
            rew = r_net - lam * (ar * ar)
            q_next = Q[st_l[i + 1]]
            max_next = max(q_next[0], q_next[1], q_next[2], q_next[3])
            q_s[ai] += lr * (rew + gamma * max_next - q_s[ai])
            prev_a = a

    return np.array(Q, dtype=float)


def _eval_slice(name: str, r: np.ndarray, w: np.ndarray, turn: np.ndarray) -> dict[str, Any]:
    cum = np.cumprod(1.0 + r)
    tot = (float(cum[-1]) - 1.0) * 100.0
    yrs = max(len(r) / 252.0, 1e-6)
    cagr = (float(cum[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if cum[-1] > 0 else -100.0
    mu, sd = float(np.mean(r)), float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    vol = sd * math.sqrt(252.0) * 100.0
    sh = (mu / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    dd = float(np.min(cum / np.maximum.accumulate(cum) - 1.0)) * 100.0
    calmar = (cagr / abs(dd)) if dd < -1e-9 else 0.0
    return {
        "model": name,
        "total_ret_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "ann_vol_pct": round(vol, 2),
        "sharpe": round(sh, 2),
        "max_dd_pct": round(dd, 2),
        "calmar": round(calmar, 2),
        "ann_turnover": round(float(np.mean(turn) * 252.0), 2),
        "avg_exposure_pct": round(float(np.mean(w) * 100.0), 1),
    }


def _sim(w: np.ndarray, y_ret: np.ndarray, tc_bps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wc = np.clip(w, 0.0, 1.3)
    turn = np.abs(np.diff(np.concatenate([[wc[0]], wc])))
    r = wc * y_ret - (tc_bps / 10000.0) * turn
    return r, wc, turn


def run_sure_walkforward_engine(
    df: pd.DataFrame,
    *,
    warmup: int = 60,
    step: int = 63,
    blend: float = 0.70,
    tc_bps: float = 2.0,
    purge: bool = False,
    lag_us10y: bool = False,
    exec_delay: bool = False,
) -> dict[str, Any]:
    """Run strictly causal expanding walk-forward SURE engine across df."""
    N = len(df)
    if N < warmup + 10:
        raise ValueError(f"Need at least {warmup + 10} aligned daily bars (got {N}).")

    d_work = df.copy()
    if lag_us10y:
        d_work["us10y_chg_20d"] = d_work["us10y_chg_20d"].shift(1).bfill()

    boc_vol, boc_cp5d = run_bocpd_expanding(d_work, hazard_lam=20.0, kappa0=1.0, alpha0=2.0)

    feat_hmm = ["ret_spx", "log_rv", "rs_skew", "trend_20d", "act_z"]
    X_hmm_raw = d_work[feat_hmm].ewm(span=5, adjust=False).mean().values
    rv_arr = d_work["rv_ann"].values.astype(float)
    trend_arr = d_work["trend_20d"].values.astype(float)
    ychg_arr = d_work["us10y_chg_20d"].values.astype(float)
    vix_dec_arr = d_work["vix_dec"].values.astype(float)
    har_1d = d_work["har_1d"].values.astype(float)
    har_5d = d_work["har_5d"].values.astype(float)
    har_22d = d_work["har_22d"].values.astype(float)
    next_rv_arr = d_work["next_rv"].fillna(d_work["rv_ann"]).values.astype(float)
    next_ret_arr = d_work["next_ret_spx"].fillna(0.0).values.astype(float)

    hmm_state_all = np.zeros(N, dtype=int)
    hmm_probs_all = np.zeros((N, 3), dtype=float)
    har_vol_all = np.zeros(N, dtype=float)
    w_q_ens5_all = np.zeros(N, dtype=float)
    rl_state_all = np.zeros(N, dtype=int)
    last_seed_votes = np.zeros((N, 5), dtype=float)

    latest_q_tables: list[np.ndarray] = []
    latest_q33, latest_q66 = 0.0, 0.0
    latest_st_tr = np.zeros(0, dtype=int)
    last_refit_date = str(d_work["date_ny"].iloc[warmup])
    har_vix_active = False

    for b_start in range(warmup, N, step):
        b_end = min(b_start + step, N)
        tr_end = max(24, (b_start - 1) if purge else b_start)
        tr_slice = slice(0, tr_end)
        blk_slice = slice(b_start, b_end)
        last_refit_date = str(d_work["date_ny"].iloc[b_start])

        # 1. Optimal HMM K=3, diag, EMA5 (pure NumPy/SciPy via oil_hmm_cli.GaussianHMM)
        X_tr_h = X_hmm_raw[tr_slice]
        try:
            m_h = GaussianHMM(n_states=3, cov_type="diag", stickiness=2.0, max_iter=120, n_init=4, seed=42)
            m_h.fit(X_tr_h, vol_sort_col=1)
            f_tr = m_h.score_and_filter(X_tr_h)["filtered_probs"]
            st_tr = f_tr.argmax(axis=1)
            vc = pd.Series(st_tr).value_counts()
            if len(vc) < 3 or int(vc.min()) < 3:
                raise ValueError("Degenerate early block")
            order = pd.DataFrame({"s": st_tr, "rv": rv_arr[tr_slice]}).groupby("s")["rv"].mean().sort_values().index.tolist()
            p_upto = m_h.score_and_filter(X_hmm_raw[:b_end])["filtered_probs"][:, order]
            hmm_probs_all[blk_slice] = p_upto[blk_slice]
            hmm_state_all[blk_slice] = p_upto[blk_slice].argmax(axis=1)
        except Exception:
            q33_h, q66_h = float(np.quantile(rv_arr[tr_slice], 0.33)), float(np.quantile(rv_arr[tr_slice], 0.66))
            s_fb = np.where(rv_arr[blk_slice] <= q33_h, 0, np.where(rv_arr[blk_slice] <= q66_h, 1, 2))
            hmm_state_all[blk_slice] = s_fb
            for idx_rel, sv in enumerate(s_fb):
                hmm_probs_all[b_start + idx_rel, int(sv)] = 1.0

        # 2. HAR-RV (+VIX when >=100 VIX train rows and finite block VIX)
        # Exclude boundary target next_rv[tr_end - 1] strictly so train never peeks into b_start
        tr_reg_end = max(10, tr_end - 1)
        valid_vix_tr = int(np.sum(~np.isnan(vix_dec_arr[:tr_reg_end])))
        blk_vix_ok = not np.any(np.isnan(vix_dec_arr[blk_slice]))
        if valid_vix_tr >= 100 and blk_vix_ok:
            ok = ~np.isnan(vix_dec_arr[:tr_reg_end])
            X_har = np.column_stack([har_1d[:tr_reg_end][ok], har_5d[:tr_reg_end][ok], har_22d[:tr_reg_end][ok], vix_dec_arr[:tr_reg_end][ok]])
            y_har = next_rv_arr[:tr_reg_end][ok]
            coef, b0 = solve_ridge(X_har, y_har, alpha=1.0)
            X_blk = np.column_stack([har_1d[blk_slice], har_5d[blk_slice], har_22d[blk_slice], vix_dec_arr[blk_slice]])
            har_vol_all[blk_slice] = np.clip(X_blk @ coef + b0, 0.03, 1.5)
            har_vix_active = True
        else:
            X_har = np.column_stack([har_1d[:tr_reg_end], har_5d[:tr_reg_end], har_22d[:tr_reg_end]])
            y_har = next_rv_arr[:tr_reg_end]
            coef, b0 = solve_ridge(X_har, y_har, alpha=1.0)
            X_blk = np.column_stack([har_1d[blk_slice], har_5d[blk_slice], har_22d[blk_slice]])
            har_vol_all[blk_slice] = np.clip(X_blk @ coef + b0, 0.03, 1.5)
            har_vix_active = False

        # 3. 5-Seed Tabular Q-Learning (seeds 0..4, gamma=0.5, lam=2.0)
        q33 = float(np.quantile(rv_arr[tr_slice], 0.33))
        q66 = float(np.quantile(rv_arr[tr_slice], 0.66))
        vt_all = np.where(rv_arr[:b_end] <= q33, 0, np.where(rv_arr[:b_end] <= q66, 1, 2))
        st_upto = vt_all * 4 + (trend_arr[:b_end] > 0).astype(int) * 2 + (ychg_arr[:b_end] > 0.25).astype(int)
        rl_state_all[blk_slice] = st_upto[blk_slice]

        # Train up to tr_end; note train_q_fast iterates 0..len(st_tr)-2 so next_ret_arr[tr_end-1] is NOT used in update
        q_tables = []
        ens_w = np.zeros(b_end - b_start, dtype=float)
        for j_sd, sd in enumerate((0, 1, 2, 3, 4)):
            Q_s = train_q_fast(st_upto[tr_slice], next_ret_arr[tr_slice], gamma=0.5, lam=2.0, tc_bps=tc_bps, seed=sd, episodes=200)
            q_tables.append(Q_s)
            acts_blk = ACTIONS[Q_s[st_upto[blk_slice]].argmax(axis=1)]
            ens_w += acts_blk
            last_seed_votes[blk_slice, j_sd] = acts_blk
        w_q_ens5_all[blk_slice] = ens_w / 5.0

        latest_q_tables = q_tables
        latest_q33, latest_q66 = q33, q66
        latest_st_tr = st_upto[tr_slice]

    # Slice evaluation region [warmup : N]
    boc_v_ev = boc_vol[warmup:]
    boc_cp_ev = boc_cp5d[warmup:]
    hmm_ev = hmm_state_all[warmup:]
    hmm_p_ev = hmm_probs_all[warmup:]
    har_ev = har_vol_all[warmup:]
    ychg_ev = ychg_arr[warmup:]
    rv_ev = rv_arr[warmup:]
    w_rl_ev = w_q_ens5_all[warmup:]
    rl_st_ev = rl_state_all[warmup:]
    seed_votes_ev = last_seed_votes[warmup:]

    n_ev = N - warmup
    reg_ev = np.zeros(n_ev, dtype=int)
    break_dir_ev: list[str] = []
    for t in range(n_ev):
        prev_bv = boc_v_ev[t - 1] if t > 0 else boc_v_ev[0]
        is_up = (boc_v_ev[t] > prev_bv) or (rv_ev[t] > boc_v_ev[t])
        bdir = "UP" if is_up else "COOLING"
        break_dir_ev.append(bdir if boc_cp_ev[t] > 0.30 else "NONE")
        if hmm_ev[t] == 2:
            reg_ev[t] = 4
        elif ychg_ev[t] > 0.25:
            reg_ev[t] = 3
        elif boc_cp_ev[t] > 0.30:
            reg_ev[t] = 2
        elif hmm_ev[t] == 1:
            reg_ev[t] = 1
        else:
            reg_ev[t] = 0

    w_boc_ev = np.where(boc_cp_ev > 0.30, 0.30, np.clip(0.14 / boc_v_ev, 0.20, 1.15))
    w_hmm_ev = np.where(hmm_ev == 2, 0.20, np.where(hmm_ev == 0, 1.10, 0.85))
    w_sure_ev = blend * w_boc_ev + (1.0 - blend) * w_rl_ev
    w_sure_50 = 0.50 * w_boc_ev + 0.50 * w_rl_ev

    if exec_delay:
        w_boc_ev = np.concatenate([[w_boc_ev[0]], w_boc_ev[:-1]])
        w_rl_ev = np.concatenate([[w_rl_ev[0]], w_rl_ev[:-1]])
        w_hmm_ev = np.concatenate([[w_hmm_ev[0]], w_hmm_ev[:-1]])
        w_sure_ev = np.concatenate([[w_sure_ev[0]], w_sure_ev[:-1]])
        w_sure_50 = np.concatenate([[w_sure_50[0]], w_sure_50[:-1]])

    return {
        "df_eval": d_work.iloc[warmup:].copy().reset_index(drop=True),
        "reg_id": reg_ev,
        "break_dir": break_dir_ev,
        "hmm_state": hmm_ev,
        "hmm_probs": hmm_p_ev,
        "bocpd_vol": boc_v_ev,
        "bocpd_cp5d": boc_cp_ev,
        "har_vol": har_ev,
        "har_vix_active": har_vix_active,
        "w_bocpd": w_boc_ev,
        "w_rl_ens5": w_rl_ev,
        "w_hmm": w_hmm_ev,
        "w_sure": w_sure_ev,
        "w_sure_50": w_sure_50,
        "rl_state": rl_st_ev,
        "seed_votes": seed_votes_ev,
        "last_refit_date": last_refit_date,
        "latest_q_tables": latest_q_tables,
        "latest_q33": latest_q33,
        "latest_q66": latest_q66,
        "latest_st_tr": latest_st_tr,
        "blend": blend,
        "tc_bps": tc_bps,
    }


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def run_regime_snapshot(
    *,
    source: str = "live",
    data_dir: str = "Data_market/Equitas",
    range_str: str = "5y",
    warmup: int = 60,
    step: int = 63,
    blend: float = 0.70,
    tail: int = 5,
    df_override: tuple[pd.DataFrame, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if df_override is not None:
        df, prov = df_override
    elif source == "local":
        df, prov = load_local_equitas_panel(data_dir)
    else:
        df, prov = fetch_live_spx_panel(range_str=range_str)

    eng = run_sure_walkforward_engine(df, warmup=warmup, step=step, blend=blend, tc_bps=2.0)
    de = eng["df_eval"]
    n_ev = len(de)
    i = n_ev - 1
    rid = int(eng["reg_id"][i])
    bdir = eng["break_dir"][i]
    disp_lbl = f"{REGIME_META[rid]['code']}: {REGIME_META[rid]['name']}" + (f" ({bdir})" if rid == 2 else "")

    tail_n = max(1, min(int(tail), n_ev))
    recent = []
    for k in range(n_ev - tail_n, n_ev):
        r_k = int(eng["reg_id"][k])
        bd_k = eng["break_dir"][k]
        recent.append(
            {
                "date": str(de["date_ny"].iloc[k]),
                "spx": round(float(de["spx_close"].iloc[k]), 2),
                "vix": round(float(de["vix_close"].iloc[k]), 2) if pd.notna(de["vix_close"].iloc[k]) else None,
                "rv_pct": round(float(de["rv_ann"].iloc[k] * 100.0), 2),
                "regime": f"{REGIME_META[r_k]['code']}:{REGIME_META[r_k]['name']}" + (f"({bd_k})" if r_k == 2 else ""),
                "cp5d": round(float(eng["bocpd_cp5d"][k]), 3),
                "sure_70_30_pct": round(float(eng["w_sure"][k] * 100.0), 1),
            }
        )

    vix_last = round(float(de["vix_close"].iloc[i]), 2) if pd.notna(de["vix_close"].iloc[i]) else None
    vrp_last = round(float(de["vrp"].iloc[i] * 100.0), 2) if pd.notna(de["vrp"].iloc[i]) else None

    return {
        "asof_date": str(de["date_ny"].iloc[i]),
        "last_refit_date": eng["last_refit_date"],
        "provenance": prov,
        "market": {
            "spx_close": round(float(de["spx_close"].iloc[i]), 2),
            "vix_close": vix_last,
            "us10y_close": round(float(de["us10y_close"].iloc[i]), 3),
            "us10y_chg_20d_bp": round(float(de["us10y_chg_20d"].iloc[i] * 100.0), 1),
            "rv_ann_pct": round(float(de["rv_ann"].iloc[i] * 100.0), 2),
            "vrp_pct": vrp_last,
        },
        "module1_regime_label": {
            "regime_id": rid,
            "code": REGIME_META[rid]["code"],
            "name": REGIME_META[rid]["name"],
            "break_direction": bdir,
            "display_label": disp_lbl,
            "hmm_state": int(eng["hmm_state"][i]),
            "hmm_causal_probs": [round(float(x), 3) for x in eng["hmm_probs"][i]],
            "rl_state_id": int(eng["rl_state"][i]),
            "rl_state_label": STATE_LABELS[int(eng["rl_state"][i])],
        },
        "module2_risk_gauge": {
            "har_pred_vol_pct": round(float(eng["har_vol"][i] * 100.0), 2),
            "har_includes_vix": bool(eng["har_vix_active"]),
            "bocpd_pred_vol_pct": round(float(eng["bocpd_vol"][i] * 100.0), 2),
            "bocpd_cp5d_prob": round(float(eng["bocpd_cp5d"][i]), 3),
        },
        "module3_allocation": {
            "sure_coresat_70_30_pct": round(float(eng["w_sure"][i] * 100.0), 1),
            "sure_coresat_50_50_pct": round(float(eng["w_sure_50"][i] * 100.0), 1),
            "bocpd_core_pct": round(float(eng["w_bocpd"][i] * 100.0), 1),
            "rl_5seed_satellite_pct": round(float(eng["w_rl_ens5"][i] * 100.0), 1),
            "rl_seed_votes_pct": [int(round(float(x) * 100.0)) for x in eng["seed_votes"][i]],
        },
        "guardrails": {
            "rl_cost_warning": "RL satellite alpha decays above ~5-6 bps one-way cost; above 6 bps rely on 70/30 blend or pure BOCPD core.",
            "exec_timing_note": "RL Q-Learning assumes close-of-day rebalance; 1-day execution delay lowers pure RL sharply while BOCPD core remains delay-resilient.",
        },
        "recent_tail": recent,
    }


def walkforward_backtest_spx(
    *,
    source: str = "live",
    data_dir: str = "Data_market/Equitas",
    range_str: str = "5y",
    warmup: int = 60,
    step: int = 63,
    blend: float = 0.70,
    tc_bps: float = 2.0,
    purge: bool = False,
    lag_us10y: bool = False,
    exec_delay: bool = False,
    df_override: tuple[pd.DataFrame, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if df_override is not None:
        df, prov = df_override
    elif source == "local":
        df, prov = load_local_equitas_panel(data_dir)
    else:
        df, prov = fetch_live_spx_panel(range_str=range_str)

    eng = run_sure_walkforward_engine(
        df, warmup=warmup, step=step, blend=blend, tc_bps=tc_bps, purge=purge, lag_us10y=lag_us10y, exec_delay=exec_delay
    )
    de = eng["df_eval"]
    # Evaluate strictly on rows that have a known next-day return (exclude final bar whose next_ret is NaN)
    valid_ret = de["next_ret_spx"].notna().values
    de_v = de.loc[valid_ret].reset_index(drop=True)
    y_ret = de_v["next_ret_spx"].values.astype(float)
    y_tail = (np.abs(y_ret) > 0.015).astype(float)
    n_ev = len(de_v)

    blend_pct = int(round(blend * 100))
    strat_weights = {
        f"SURE-CoreSat-{blend_pct}/{100 - blend_pct} (5S)": eng["w_sure"][valid_ret],
        "SURE-CoreSat-50/50 (5S)": eng["w_sure_50"][valid_ret],
        "BOCPD / OCPD (Core)": eng["w_bocpd"][valid_ret],
        "RL: Tabular Q-Learning (5S)": eng["w_rl_ens5"][valid_ret],
        "Optimal HMM (K=3 EMA5)": eng["w_hmm"][valid_ret],
        "SPX Buy & Hold (1.0x)": np.ones(n_ev, dtype=float),
    }

    summary = []
    dt_ev = pd.to_datetime(de_v["date_ny"])
    years = sorted(dt_ev.dt.year.unique().tolist())
    yearly: dict[str, dict[str, float]] = {str(yr): {} for yr in years}

    for name, w_arr in strat_weights.items():
        r, wc, turn = _sim(w_arr, y_ret, tc_bps=tc_bps)
        summary.append(_eval_slice(name, r, wc, turn))
        for yr in years:
            ym = (dt_ev.dt.year == yr).values
            if int(ym.sum()) >= 5:
                yearly[str(yr)][name] = _eval_slice(name, r[ym], wc[ym], turn[ym])["total_ret_pct"]

    summary.sort(key=lambda x: (x["sharpe"], x["total_ret_pct"]), reverse=True)

    reg_v = eng["reg_id"][valid_ret]
    rv_v = de_v["rv_ann"].values.astype(float) * 100.0
    vix_v = de_v["vix_close"].values.astype(float)
    profiles = []
    for rid in range(5):
        m = reg_v == rid
        cnt = int(m.sum())
        if cnt == 0:
            profiles.append({"regime": f"{REGIME_META[rid]['code']}:{REGIME_META[rid]['name']}", "days": 0})
            continue
        v_ok = vix_v[m]
        mvix = round(float(np.nanmean(v_ok)), 2) if np.any(~np.isnan(v_ok)) else None
        profiles.append(
            {
                "regime": f"{REGIME_META[rid]['code']}:{REGIME_META[rid]['name']}",
                "days": cnt,
                "share_pct": round(cnt / n_ev * 100.0, 1),
                "mean_rv_pct": round(float(rv_v[m].mean()), 2),
                "mean_vix": mvix,
                "tail_shock_rate_pct": round(float(y_tail[m].mean() * 100.0), 1),
                "ann_spx_ret_pct": round(float(y_ret[m].mean() * 252.0 * 100.0), 2),
            }
        )

    return {
        "provenance": prov,
        "config": {
            "eval_range": f"{de_v['date_ny'].iloc[0]}..{de_v['date_ny'].iloc[-1]}",
            "eval_days": n_ev,
            "warmup": warmup,
            "step": step,
            "blend_bocpd": blend,
            "tc_bps": tc_bps,
            "purge": purge,
            "lag_us10y": lag_us10y,
            "exec_delay": exec_delay,
        },
        "summary_metrics": summary,
        "yearly_returns_pct": yearly,
        "regime_profiles": profiles,
    }


def inspect_q_policy(
    *,
    source: str = "live",
    data_dir: str = "Data_market/Equitas",
    range_str: str = "5y",
    warmup: int = 60,
    step: int = 63,
    df_override: tuple[pd.DataFrame, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if df_override is not None:
        df, prov = df_override
    elif source == "local":
        df, prov = load_local_equitas_panel(data_dir)
    else:
        df, prov = fetch_live_spx_panel(range_str=range_str)

    eng = run_sure_walkforward_engine(df, warmup=warmup, step=step, blend=0.70, tc_bps=2.0)
    de = eng["df_eval"]
    active_state = int(eng["rl_state"][-1])
    q_tables = eng["latest_q_tables"]
    st_tr = eng["latest_st_tr"]

    rows = []
    for s in range(12):
        votes = [float(ACTIONS[int(np.argmax(Qt[s]))]) for Qt in q_tables]
        rows.append(
            {
                "state": s,
                "label": STATE_LABELS[s],
                "train_days": int(np.sum(st_tr == s)),
                "seed_votes_pct": [int(round(v * 100)) for v in votes],
                "consensus_weight_pct": round(float(np.mean(votes) * 100.0), 1),
                "is_active_today": bool(s == active_state),
            }
        )

    return {
        "asof_date": str(de["date_ny"].iloc[-1]),
        "last_refit_date": eng["last_refit_date"],
        "provenance": prov,
        "rv_terciles_pct": {"q33": round(eng["latest_q33"] * 100.0, 2), "q66": round(eng["latest_q66"] * 100.0, 2)},
        "active_state": active_state,
        "policy_table": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spx_regime_cli",
        description="SPX Unified Regime Engine (SURE): causal R0..R4 labeling, HAR-RV+VIX / BOCPD gauge & Core-Satellite allocation.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--source", default="live", choices=("live", "local"))
        p.add_argument("--data-dir", default="Data_market/Equitas")
        p.add_argument("--range", dest="range_str", default="5y")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--step", type=int, default=63)
        p.add_argument("--format", choices=("compact", "json"), default="compact")

    p_reg = sub.add_parser("regime", help="Live/local SPX regime status, probabilities & SURE target weights")
    _add_common(p_reg)
    p_reg.add_argument("--blend", type=float, default=0.70)
    p_reg.add_argument("--tail", type=int, default=5)

    p_bt = sub.add_parser("backtest", help="Expanding walk-forward backtest of SURE vs BOCPD, RL, HMM & SPX B&H")
    _add_common(p_bt)
    p_bt.add_argument("--blend", type=float, default=0.70)
    p_bt.add_argument("--tc-bps", type=float, default=2.0)
    p_bt.add_argument("--purge", action="store_true")
    p_bt.add_argument("--lag-us10y", action="store_true")
    p_bt.add_argument("--exec-delay", action="store_true")

    p_pol = sub.add_parser("policy", help="Inspect latest refit 12-state 5-seed Tabular Q-Learning policy consensus")
    _add_common(p_pol)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "regime":
            out = run_regime_snapshot(
                source=args.source,
                data_dir=args.data_dir,
                range_str=args.range_str,
                warmup=args.warmup,
                step=args.step,
                blend=args.blend,
                tail=args.tail,
            )
        elif args.cmd == "backtest":
            out = walkforward_backtest_spx(
                source=args.source,
                data_dir=args.data_dir,
                range_str=args.range_str,
                warmup=args.warmup,
                step=args.step,
                blend=args.blend,
                tc_bps=args.tc_bps,
                purge=args.purge,
                lag_us10y=args.lag_us10y,
                exec_delay=args.exec_delay,
            )
        elif args.cmd == "policy":
            out = inspect_q_policy(
                source=args.source,
                data_dir=args.data_dir,
                range_str=args.range_str,
                warmup=args.warmup,
                step=args.step,
            )
        else:
            raise ValueError(f"Unknown command: {args.cmd}")

        print(
            json.dumps(
                out,
                indent=2 if args.format == "json" else None,
                separators=(",", ":") if args.format == "compact" else None,
                default=str,
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
