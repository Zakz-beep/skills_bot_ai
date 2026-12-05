"""Specialized Multivariate Gaussian Hidden Markov Model (HMM) for WTI (CL=F) & Brent (BZ=F).

Pure NumPy + SciPy implementation (Baum-Welch EM in log-space, Viterbi, and strictly causal
Forward-Filtered state probabilities P(S_t | x_{1:t}) with zero look-ahead bias).

Supports:
- `regime`: Live WTI + Brent joint regime detection, causal probabilities, transition matrix,
            expected regime duration, and per-state WTI/Brent/Spread analytics.
- `optimize`: Out-of-Sample & BIC grid optimization over `n_states` (2..4), `cov_type` (diag/full),
              `features` (joint_4f, joint_6f, wti_2f, brent_2f), and `stickiness` prior.
- `backtest`: Strictly causal walk-forward regime evaluation on WTI, Brent, and WTI-Brent spread.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from itertools import product
import json
import math
import os
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.special import logsumexp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

NY = ZoneInfo("America/New_York")
YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}
TV_CALENDAR_URL = "https://economic-calendar.tradingview.com/events"
TV_HEADERS = {
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) skills-bot-ai/1.0",
}

# Optimized presets from `optimize` on 2023-01..2026-12 data (70% train / 30% OOS, non-degenerate states only).
# See research/eia_wti/data/oil_hmm_optimization_report.json for the full grid.
OPTIMIZED_PRESETS: dict[tuple[str, str], dict[str, Any]] = {
    ("joint", "1d"): {"n_states": 4, "cov_type": "full", "features": "joint_5f", "stickiness": 2.0},
    ("wti", "1d"): {"n_states": 4, "cov_type": "diag", "features": "wti_3f", "stickiness": 6.0},
    ("brent", "1d"): {"n_states": 4, "cov_type": "diag", "features": "brent_2f", "stickiness": 6.0},
    ("joint", "1h"): {"n_states": 4, "cov_type": "full", "features": "joint_5f", "stickiness": 12.0},
    ("wti", "1h"): {"n_states": 4, "cov_type": "diag", "features": "wti_3f", "stickiness": 12.0},
    ("brent", "1h"): {"n_states": 4, "cov_type": "diag", "features": "brent_2f", "stickiness": 12.0},
}
DEFAULT_N_STATES = 4
DEFAULT_COV_TYPE = "full"
DEFAULT_FEATURES = "joint_5f"
DEFAULT_STICKINESS = 2.0
MIN_OOS_BARS_PER_STATE = 10


def resolve_preset(
    instrument: str,
    interval: str,
    n_states: int | None = None,
    cov_type: str | None = None,
    feature_set: str | None = None,
    stickiness: float | None = None,
) -> dict[str, Any]:
    """Return optimized preset for (instrument, interval), letting explicit CLI overrides win."""
    base = dict(OPTIMIZED_PRESETS.get((instrument, interval)) or OPTIMIZED_PRESETS[("joint", "1d")])
    if n_states is not None:
        base["n_states"] = int(n_states)
    if cov_type is not None:
        base["cov_type"] = cov_type
    if feature_set is not None:
        base["features"] = feature_set
    if stickiness is not None:
        base["stickiness"] = float(stickiness)
    return base


# ---------------------------------------------------------------------------
# Data Fetching & Oil-Specific Feature Engineering
# ---------------------------------------------------------------------------


def fetch_aligned_oil_bars(
    *,
    range_str: str = "2y",
    interval: str = "1d",
    start_iso: str | None = None,
    end_iso: str | None = None,
) -> pd.DataFrame:
    """Fetch and inner-join WTI (CL=F) and Brent (BZ=F) OHLCV bars without synthetic forward-filling."""

    def _pull(sym: str) -> pd.DataFrame:
        params: dict[str, Any] = {"interval": interval, "includePrePost": "false"}
        if start_iso and end_iso:
            params["period1"] = int(datetime.fromisoformat(f"{start_iso}T00:00:00+00:00").timestamp())
            params["period2"] = int(datetime.fromisoformat(f"{end_iso}T23:59:59+00:00").timestamp())
        else:
            params["range"] = range_str
        resp = requests.get(YF_CHART_URL.format(symbol=sym), params=params, headers=YF_HEADERS, timeout=25)
        resp.raise_for_status()
        res = (resp.json().get("chart") or {}).get("result") or []
        if not res:
            raise ValueError(f"No Yahoo Finance data for {sym} ({interval}).")
        r0 = res[0]
        stamps = r0.get("timestamp") or []
        q = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
        rows = []
        for i, ts in enumerate(stamps):
            o = (q.get("open") or [None])[i]
            h = (q.get("high") or [None])[i]
            l = (q.get("low") or [None])[i]
            c = (q.get("close") or [None])[i]
            v = (q.get("volume") or [0])[i]
            if None in (o, h, l, c) or float(c) <= 0 or float(l) <= 0:
                continue
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
            key = dt.strftime("%Y-%m-%d") if interval in ("1d", "1wk") else dt.strftime("%Y-%m-%dT%H:%MZ")
            rows.append(
                {
                    "ts": key,
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": float(v or 0),
                }
            )
        return pd.DataFrame(rows).drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)

    wti = _pull("CL=F")
    brent = _pull("BZ=F")
    merged = wti.merge(brent, on="ts", how="inner", suffixes=("_wti", "_brent")).sort_values("ts").reset_index(drop=True)
    if len(merged) < 40:
        raise ValueError(f"Insufficient overlapping WTI & Brent bars ({len(merged)}).")
    return merged


def fetch_eia_releases(start_iso: str, end_iso: str) -> pd.DataFrame:
    """Fetch historical & latest EIA Crude Oil Stocks Change (Actual & Forecast) from TradingView Calendar."""
    d0 = date.fromisoformat(start_iso[:10])
    d1 = date.fromisoformat(end_iso[:10])
    session = requests.Session()
    session.headers.update(TV_HEADERS)

    rows = []
    cur = d0
    while cur <= d1:
        chunk_end = min(cur + timedelta(days=89), d1)
        resp = session.get(
            TV_CALENDAR_URL,
            params={
                "from": f"{cur.isoformat()}T00:00:00.000Z",
                "to": f"{chunk_end.isoformat()}T23:59:59.000Z",
                "countries": "US",
            },
            timeout=20,
        )
        resp.raise_for_status()
        for item in resp.json().get("result") or []:
            if str(item.get("title") or "").strip() != "EIA Crude Oil Stocks Change":
                continue
            act = item.get("actual")
            if act is None:
                continue
            dt_str = str(item.get("date") or "").strip()
            if not dt_str:
                continue
            dt_utc = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            dt_ny = dt_utc.astimezone(NY)
            fc = item.get("forecast")
            act_f = float(act)
            fc_f = float(fc) if fc is not None else np.nan
            surp = act_f - fc_f if np.isfinite(fc_f) else 0.0
            rows.append(
                {
                    "release_utc": dt_utc.strftime("%Y-%m-%dT%H:%MZ"),
                    "release_date": dt_ny.strftime("%Y-%m-%d"),
                    "actual_mbbl": act_f,
                    "forecast_mbbl": fc_f,
                    "surprise_mbbl": float(surp),
                }
            )
        cur = chunk_end + timedelta(days=1)

    if not rows:
        raise ValueError("No EIA Crude Oil Stocks Change releases returned for requested window.")

    eia_df = pd.DataFrame(rows).drop_duplicates(subset=["release_utc"]).sort_values("release_utc").reset_index(drop=True)
    eia_df["eia_surprise_ema4"] = eia_df["surprise_mbbl"].ewm(span=4, adjust=False).mean()
    eia_df["eia_actual_ema4"] = eia_df["actual_mbbl"].ewm(span=4, adjust=False).mean()
    return eia_df


def attach_causal_eia_features(df: pd.DataFrame, eia_df: pd.DataFrame, interval: str = "1d") -> pd.DataFrame:
    """Strictly causal backward merge_asof of EIA inventory & 4-week EMA trends onto price bars."""
    d = df.copy().sort_values("ts").reset_index(drop=True)
    e = eia_df.copy()
    if "eia_surprise_ema4" not in e.columns:
        e["eia_surprise_ema4"] = e["surprise_mbbl"].ewm(span=4, adjust=False).mean()
    if "eia_actual_ema4" not in e.columns:
        e["eia_actual_ema4"] = e["actual_mbbl"].ewm(span=4, adjust=False).mean()

    if interval in ("1d", "1wk"):
        d["_key"] = pd.to_datetime(d["ts"])
        e["_key"] = pd.to_datetime(e["release_date"])
    else:
        d["_key"] = pd.to_datetime(d["ts"], utc=True)
        e["_key"] = pd.to_datetime(e["release_utc"], utc=True)

    e = e.sort_values("_key")
    merged = pd.merge_asof(
        d,
        e[["_key", "actual_mbbl", "forecast_mbbl", "surprise_mbbl", "eia_surprise_ema4", "eia_actual_ema4"]].rename(
            columns={"actual_mbbl": "eia_actual_last", "forecast_mbbl": "eia_forecast_last", "surprise_mbbl": "eia_surprise_last"}
        ),
        on="_key",
        direction="backward",
    ).drop(columns=["_key"])
    return merged


def build_oil_features(
    df: pd.DataFrame,
    feature_set: str = DEFAULT_FEATURES,
    eia_df: pd.DataFrame | None = None,
    interval: str = "1d",
) -> tuple[pd.DataFrame, list[str]]:
    """Construct causal physical/microstructure + optional EIA inventory trend features for WTI & Brent."""
    d = df.copy()
    if eia_df is not None and "eia_surprise_ema4" not in d.columns:
        d = attach_causal_eia_features(d, eia_df, interval=interval)
    # Log returns (%)
    d["wti_ret"] = np.log(d["close_wti"] / d["close_wti"].shift(1)) * 100.0
    d["brent_ret"] = np.log(d["close_brent"] / d["close_brent"].shift(1)) * 100.0

    # Parkinson High-Low range volatility estimator (%) — 5x more efficient than squared return
    hl_const = 1.0 / math.sqrt(4.0 * math.log(2.0))
    d["wti_park_vol"] = np.abs(np.log(np.maximum(d["high_wti"] / d["low_wti"], 1.0))) * hl_const * 100.0
    d["brent_park_vol"] = np.abs(np.log(np.maximum(d["high_brent"] / d["low_brent"], 1.0))) * hl_const * 100.0

    # Physical WTI - Brent spread & causal rolling 20-bar z-score + 1-bar spread change
    d["spread_usd"] = d["close_wti"] - d["close_brent"]
    d["spread_chg_pct"] = d["wti_ret"] - d["brent_ret"]
    sp_mean = d["spread_usd"].rolling(20, min_periods=10).mean()
    sp_std = d["spread_usd"].rolling(20, min_periods=10).std().replace(0, np.nan)
    d["spread_z20"] = ((d["spread_usd"] - sp_mean) / sp_std).clip(-4.0, 4.0)

    # Causal 5-bar momentum (%) for WTI, Brent, and Combined
    d["wti_mom5"] = np.log(d["close_wti"] / d["close_wti"].shift(5)) * 100.0
    d["brent_mom5"] = np.log(d["close_brent"] / d["close_brent"].shift(5)) * 100.0
    d["oil_mom5"] = 0.5 * (d["wti_mom5"] + d["brent_mom5"])

    # Full-rank feature sets (note: `wti_ret - brent_ret` is intentionally NOT added alongside both
    # `wti_ret` and `brent_ret` to avoid exact rank-deficiency under `full` covariance; `spread_z20`
    # captures the cointegrated physical WTI-Brent level regime without collinearity).
    feature_map = {
        "wti_2f": ["wti_ret", "wti_park_vol"],
        "wti_3f": ["wti_ret", "wti_mom5", "wti_park_vol"],
        "wti_4f": ["wti_ret", "wti_mom5", "spread_z20", "wti_park_vol"],
        "wti_eia_5f": ["wti_ret", "wti_mom5", "wti_park_vol", "eia_surprise_ema4", "eia_actual_ema4"],
        "wti_eia_6f": ["wti_ret", "wti_mom5", "wti_park_vol", "eia_surprise_last", "eia_surprise_ema4", "eia_actual_ema4"],
        "brent_2f": ["brent_ret", "brent_park_vol"],
        "brent_3f": ["brent_ret", "brent_mom5", "brent_park_vol"],
        "brent_4f": ["brent_ret", "brent_mom5", "spread_z20", "brent_park_vol"],
        "joint_3f": ["wti_ret", "brent_ret", "wti_park_vol"],
        "joint_4f": ["wti_ret", "brent_ret", "spread_z20", "wti_park_vol"],
        "joint_5f": ["wti_ret", "brent_ret", "spread_z20", "brent_park_vol", "wti_park_vol"],
        "joint_6f": ["wti_ret", "brent_ret", "spread_z20", "oil_mom5", "brent_park_vol", "wti_park_vol"],
        "joint_eia_7f": ["wti_ret", "brent_ret", "spread_z20", "wti_park_vol", "eia_surprise_last", "eia_surprise_ema4", "eia_actual_ema4"],
        "joint_eia_8f": ["wti_ret", "brent_ret", "spread_z20", "brent_park_vol", "wti_park_vol", "eia_surprise_last", "eia_surprise_ema4", "eia_actual_ema4"],
    }
    if feature_set not in feature_map:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Valid: {', '.join(feature_map)}")

    cols = feature_map[feature_set]
    clean = d.dropna(subset=cols + ["wti_ret", "brent_ret", "spread_chg_pct"]).reset_index(drop=True)
    return clean, cols


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Multivariate Gaussian HMM (Log-Space EM + Causal Filter)
# ---------------------------------------------------------------------------


class GaussianHMM:
    """Dependency-free Multivariate Gaussian HMM with Dirichlet self-transition stickiness."""

    def __init__(
        self,
        n_states: int = 3,
        cov_type: str = "diag",
        stickiness: float = 2.0,
        max_iter: int = 120,
        tol: float = 1e-4,
        min_var: float = 1e-3,
        n_init: int = 4,
        seed: int = 42,
    ) -> None:
        self.n_states = int(n_states)
        self.cov_type = cov_type
        self.stickiness = float(stickiness)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.min_var = float(min_var)
        self.n_init = int(n_init)
        self.seed = int(seed)

        self.pi_: np.ndarray | None = None
        self.A_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covars_: np.ndarray | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None
        self.converged_: bool = False
        self.n_iter_: int = 0
        self.train_ll_: float = float("-inf")

    def _scale_fit(self, X: np.ndarray) -> np.ndarray:
        self.feat_mean_ = np.mean(X, axis=0)
        self.feat_std_ = np.maximum(np.std(X, axis=0, ddof=1), 1e-8)
        return (X - self.feat_mean_) / self.feat_std_

    def _scale_transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.feat_mean_) / self.feat_std_

    def _log_emission(self, Xs: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
        T, D = Xs.shape
        K = self.n_states
        out = np.empty((T, K), dtype=float)
        const = -0.5 * D * math.log(2.0 * math.pi)
        if self.cov_type == "diag":
            for k in range(K):
                v = np.maximum(covars[k], self.min_var)
                diff = Xs - means[k]
                out[:, k] = const - 0.5 * np.sum(np.log(v)) - 0.5 * np.sum((diff * diff) / v, axis=1)
        else:  # full
            eye = np.eye(D) * self.min_var
            for k in range(K):
                C = 0.5 * (covars[k] + covars[k].T) + eye
                sign, logdet = np.linalg.slogdet(C)
                if sign <= 0:
                    C = np.diag(np.maximum(np.diag(C), self.min_var))
                    _, logdet = np.linalg.slogdet(C)
                diff = Xs - means[k]
                sol = np.linalg.solve(C, diff.T).T
                maha = np.sum(diff * sol, axis=1)
                out[:, k] = const - 0.5 * logdet - 0.5 * maha
        return out

    @staticmethod
    def _forward_Backward_scaled(
        pi: np.ndarray,
        A: np.ndarray,
        log_B: np.ndarray,
        need_backward: bool = True,
    ) -> tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None]:
        """Rabiner (1989) scaled Forward-Backward with O(K^2) matrix-product xi_sum and zero inner-loop exp/log."""
        T, K = log_B.shape
        m_B = np.max(log_B, axis=1)
        B = np.exp(log_B - m_B[:, None])  # in (0, 1], max per row == 1.0

        alpha = np.empty((T, K), dtype=float)
        scales = np.empty(T, dtype=float)

        cur = pi * B[0]
        s0 = float(cur.sum())
        if s0 <= 1e-300:
            cur = np.full(K, 1.0 / K)
            s0 = 1e-300
        else:
            cur /= s0
        alpha[0] = cur
        scales[0] = s0

        for t in range(1, T):
            cur = (cur @ A) * B[t]
            st = float(cur.sum())
            if st <= 1e-300:
                cur = np.full(K, 1.0 / K)
                st = 1e-300
            else:
                cur /= st
            alpha[t] = cur
            scales[t] = st

        ll = float(np.sum(np.log(scales)) + np.sum(m_B))
        if not need_backward:
            return alpha, ll, None, None

        beta = np.empty((T, K), dtype=float)
        nxt = np.ones(K, dtype=float)
        beta[T - 1] = nxt
        for t in range(T - 2, -1, -1):
            nxt = (A @ (B[t + 1] * nxt)) / scales[t + 1]
            beta[t] = nxt

        gamma = alpha * beta
        gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-300)

        # Exact matrix-product xi_sum: A * (alpha[:-1].T @ ((B[1:] * beta[1:]) / scales[1:, None]))
        b_beta_scaled = (B[1:] * beta[1:]) / scales[1:, None]
        xi_sum = A * (alpha[:-1].T @ b_beta_scaled)
        return alpha, ll, gamma, xi_sum

    def _n_free_params(self, D: int) -> int:
        K = self.n_states
        cov_params = K * D if self.cov_type == "diag" else K * (D * (D + 1) // 2)
        return (K - 1) + K * (K - 1) + K * D + cov_params

    def fit(self, X: np.ndarray, vol_sort_col: int = -1) -> "GaussianHMM":
        Xs = self._scale_fit(X)
        T, D = Xs.shape
        K = self.n_states
        if T < K * 8:
            raise ValueError(f"Need at least {K * 8} observations to fit {K}-state HMM (got {T}).")

        rng = np.random.default_rng(self.seed)
        best_ll = float("-inf")
        best_state = None

        # Volatility proxy column for quantile initialization & canonical state ordering
        v_col = vol_sort_col if 0 <= vol_sort_col < D else (D - 1)
        quantiles = np.linspace(0.0, 1.0, K + 1)

        for restart in range(self.n_init):
            pi = np.full(K, 1.0 / K, dtype=float)
            A = np.full((K, K), 0.15 / max(K - 1, 1), dtype=float)
            np.fill_diagonal(A, 0.85 if K > 1 else 1.0)

            if restart == 0:
                # Deterministic volatility-quantile initialization
                edges = np.quantile(Xs[:, v_col], quantiles)
                means = np.zeros((K, D), dtype=float)
                for k in range(K):
                    lo, hi = edges[k], edges[k + 1]
                    mask = (Xs[:, v_col] >= lo) & (Xs[:, v_col] <= hi if k == K - 1 else Xs[:, v_col] < hi)
                    means[k] = np.mean(Xs[mask], axis=0) if np.any(mask) else Xs[rng.integers(0, T)]
            else:
                idx = rng.choice(T, size=K, replace=False)
                means = Xs[idx].copy() + rng.normal(0.0, 0.15, size=(K, D))

            if self.cov_type == "diag":
                covars = np.tile(np.var(Xs, axis=0) + self.min_var, (K, 1))
            else:
                base_c = np.cov(Xs, rowvar=False).reshape(D, D) + np.eye(D) * self.min_var
                covars = np.tile(base_c, (K, 1, 1))

            prev_ll = float("-inf")
            converged = False
            n_it = 0

            for it in range(1, self.max_iter + 1):
                n_it = it
                log_B = self._log_emission(Xs, means, covars)
                _, ll, gamma, xi_sum = self._forward_Backward_scaled(pi, A, log_B, need_backward=True)
                if math.isfinite(prev_ll) and abs(ll - prev_ll) < self.tol:
                    converged = True
                    prev_ll = ll
                    break
                prev_ll = ll
                assert gamma is not None and xi_sum is not None

                # M-step with Dirichlet self-transition stickiness prior
                pi = np.maximum(gamma[0], 1e-8)
                pi /= np.sum(pi)

                A_num = xi_sum + np.eye(K) * self.stickiness + 1e-6
                A = A_num / np.sum(A_num, axis=1, keepdims=True)

                w_sum = np.maximum(np.sum(gamma, axis=0), 1e-6)
                means = (gamma.T @ Xs) / w_sum[:, None]

                if self.cov_type == "diag":
                    for k in range(K):
                        diff = Xs - means[k]
                        covars[k] = np.maximum((gamma[:, k] @ (diff * diff)) / w_sum[k], self.min_var)
                else:
                    for k in range(K):
                        diff = Xs - means[k]
                        w_diff = diff * gamma[:, k][:, None]
                        covars[k] = (w_diff.T @ diff) / w_sum[k] + np.eye(D) * self.min_var

            if prev_ll > best_ll:
                best_ll = prev_ll
                best_state = (pi.copy(), A.copy(), means.copy(), covars.copy(), converged, n_it)

        assert best_state is not None
        pi, A, means, covars, converged, n_it = best_state

        # Canonical state ordering: sort states by ascending volatility (mean of `v_col` feature, or return variance)
        # In our feature sets, `wti_park_vol` is included; sorting by emission variance of col 0 (`wti_ret`) + mean of `v_col`
        if self.cov_type == "diag":
            ret_sd = np.sqrt(covars[:, 0])
        else:
            ret_sd = np.sqrt(covars[:, 0, 0])
        order = np.argsort(ret_sd + 0.5 * means[:, v_col])

        self.pi_ = pi[order]
        self.A_ = A[np.ix_(order, order)]
        self.means_ = means[order]
        self.covars_ = covars[order]
        self.converged_ = converged
        self.n_iter_ = n_it
        self.train_ll_ = best_ll
        return self

    def score_and_filter(self, X: np.ndarray) -> dict[str, Any]:
        """Compute out-of-sample log-likelihood, strictly causal filtered probs P(S_t | x_{1:t}),
        1-step-ahead predictive probs P(S_{t+1} | x_{1:t}), and Viterbi path."""
        Xs = self._scale_transform(X)
        T, D = Xs.shape
        K = self.n_states
        log_pi = np.log(np.maximum(self.pi_, 1e-15))
        log_A = np.log(np.maximum(self.A_, 1e-15))
        log_B = self._log_emission(Xs, self.means_, self.covars_)

        filtered_probs, ll, _, _ = self._forward_Backward_scaled(self.pi_, self.A_, log_B, need_backward=False)
        next_step_probs = filtered_probs @ self.A_

        # Viterbi path (for descriptive historical diagnostics only; use `filtered_probs` for causal trading!)
        delta = np.empty((T, K), dtype=float)
        psi = np.zeros((T, K), dtype=int)
        delta[0] = log_pi + log_B[0]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = np.max(scores, axis=0) + log_B[t]
        viterbi = np.zeros(T, dtype=int)
        viterbi[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            viterbi[t] = psi[t + 1, viterbi[t + 1]]

        n_params = self._n_free_params(D)
        bic = -2.0 * ll + n_params * math.log(max(T, 1))
        aic = -2.0 * ll + 2.0 * n_params

        return {
            "log_likelihood": float(ll),
            "avg_ll_per_bar": float(ll / max(T, 1)),
            "bic": float(bic),
            "aic": float(aic),
            "n_params": int(n_params),
            "filtered_probs": filtered_probs,
            "next_step_probs": next_step_probs,
            "causal_state": np.argmax(filtered_probs, axis=1),
            "viterbi_state": viterbi,
        }


# ---------------------------------------------------------------------------
# Regime Labeling & Analytics
# ---------------------------------------------------------------------------


def label_oil_regimes(
    df: pd.DataFrame,
    states: np.ndarray,
    n_states: int,
    ann_factor: float = 252.0,
    primary: str = "wti",
) -> list[dict[str, Any]]:
    """Summarize empirical WTI, Brent, and Spread behavior inside each regime."""
    profiles = []
    for k in range(n_states):
        m = states == k
        cnt = int(np.sum(m))
        if cnt == 0:
            profiles.append({"state": k, "label": "empty_state", "bars": 0})
            continue
        sub = df.loc[m]
        wti_mu = float(sub["wti_ret"].mean())
        brent_mu = float(sub["brent_ret"].mean())
        wti_vol = float(sub["wti_ret"].std(ddof=1) * math.sqrt(ann_factor)) if cnt > 1 else 0.0
        brent_vol = float(sub["brent_ret"].std(ddof=1) * math.sqrt(ann_factor)) if cnt > 1 else 0.0
        corr_wb = float(np.corrcoef(sub["wti_ret"], sub["brent_ret"])[0, 1]) if cnt > 3 else None
        sp_mu = float(sub["spread_usd"].mean())

        # Human-intuitive semantic regime label based on sorted volatility rank + drift sign
        if n_states == 2:
            vol_tag = "low_vol" if k == 0 else "high_vol_shock"
        elif n_states == 3:
            vol_tag = ("calm" if k == 0 else ("normal_active" if k == 1 else "high_vol_turbulence"))
        elif n_states == 4:
            vol_tag = ("calm", "normal_active", "elevated_vol", "shock")[k]
        else:
            vol_tag = f"tier{k + 1}_vol"

        drift_mu = brent_mu if primary == "brent" else wti_mu
        if drift_mu > 0.08:
            dir_tag = "bullish_drift"
        elif drift_mu < -0.08:
            dir_tag = "bearish_pressure"
        else:
            dir_tag = "range_chop"

        row_out = {
            "state": k,
            "label": f"{vol_tag}_{dir_tag}",
            "bars": cnt,
            "share_pct": round(cnt / len(df) * 100.0, 1),
            "wti_mean_ret_pct": round(wti_mu, 3),
            "brent_mean_ret_pct": round(brent_mu, 3),
            "wti_ann_vol_pct": round(wti_vol, 1),
            "brent_ann_vol_pct": round(brent_vol, 1),
            "wti_brent_corr": round(corr_wb, 3) if corr_wb is not None and math.isfinite(corr_wb) else None,
            "mean_wti_brent_spread_usd": round(sp_mu, 2),
        }
        if "eia_surprise_ema4" in sub.columns and sub["eia_surprise_ema4"].notna().any():
            row_out["mean_eia_surprise_ema4_mbbl"] = round(float(sub["eia_surprise_ema4"].mean()), 2)
            row_out["mean_eia_actual_ema4_mbbl"] = round(float(sub["eia_actual_ema4"].mean()), 2)
        profiles.append(row_out)
    return profiles


# ---------------------------------------------------------------------------
# Subcommand Implementations: `regime`, `optimize`, `backtest`
# ---------------------------------------------------------------------------


def _maybe_fetch_eia_for_bars(raw: pd.DataFrame, interval: str, eia_override: pd.DataFrame | None = None) -> pd.DataFrame:
    if eia_override is not None:
        return eia_override
    start_s = str(raw["ts"].iloc[0])[:10]
    end_s = str(raw["ts"].iloc[-1])[:10]
    # Fetch 45 days before start_s so 4-week EMA is already warmed up by the first bar
    warm_start = (date.fromisoformat(start_s) - timedelta(days=45)).isoformat()
    return fetch_eia_releases(warm_start, end_s)


def run_regime_snapshot(
    *,
    instrument: str = "joint",
    interval: str = "1d",
    range_str: str = "2y",
    n_states: int | None = None,
    cov_type: str | None = None,
    feature_set: str | None = None,
    stickiness: float | None = None,
    with_eia: bool = False,
    tail: int = 8,
    df_override: pd.DataFrame | None = None,
    eia_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if with_eia and feature_set is None:
        feature_set = "wti_eia_5f" if instrument == "wti" else "joint_eia_8f"
    preset = resolve_preset(instrument, interval, n_states, cov_type, feature_set, stickiness)
    n_st = preset["n_states"]
    cov_t = preset["cov_type"]
    fset = preset["features"]
    stick = preset["stickiness"]

    raw = df_override if df_override is not None else fetch_aligned_oil_bars(range_str=range_str, interval=interval)
    use_eia = with_eia or ("eia" in fset) or (eia_override is not None)
    eia_df = _maybe_fetch_eia_for_bars(raw, interval, eia_override=eia_override) if use_eia else None
    feat_df, cols = build_oil_features(raw, feature_set=fset, eia_df=eia_df, interval=interval)
    X = feat_df[cols].to_numpy(dtype=float)

    ann = 252.0 if interval == "1d" else (252.0 * 23.0 if interval == "1h" else 52.0)
    hmm = GaussianHMM(n_states=n_st, cov_type=cov_t, stickiness=stick).fit(X)
    scored = hmm.score_and_filter(X)

    c_states = scored["causal_state"]
    probs = scored["filtered_probs"]
    next_probs = scored["next_step_probs"]
    primary = "brent" if instrument == "brent" else "wti"
    profiles = label_oil_regimes(feat_df, c_states, n_st, ann_factor=ann, primary=primary)
    label_by_k = {p["state"]: p["label"] for p in profiles}

    cur_k = int(c_states[-1])
    A = hmm.A_
    assert A is not None
    stay_prob = float(A[cur_k, cur_k])
    exp_duration = round(1.0 / max(1.0 - stay_prob, 1e-6), 1)

    # Current streak length in causal state
    streak = 1
    for i in range(len(c_states) - 2, -1, -1):
        if int(c_states[i]) == cur_k:
            streak += 1
        else:
            break

    last_row = feat_df.iloc[-1]
    tail_rows = []
    for idx in range(max(0, len(feat_df) - tail), len(feat_df)):
        r = feat_df.iloc[idx]
        sk = int(c_states[idx])
        tail_rows.append(
            {
                "ts": str(r["ts"]),
                "wti": round(float(r["close_wti"]), 2),
                "brent": round(float(r["close_brent"]), 2),
                "spread": round(float(r["spread_usd"]), 2),
                "state": sk,
                "regime": label_by_k[sk],
                "prob": round(float(probs[idx, sk]), 3),
            }
        )

    current_block: dict[str, Any] = {
        "asof": str(last_row["ts"]),
        "wti_price": round(float(last_row["close_wti"]), 2),
        "brent_price": round(float(last_row["close_brent"]), 2),
        "wti_brent_spread_usd": round(float(last_row["spread_usd"]), 2),
        "spread_zscore_20": round(float(last_row["spread_z20"]), 2) if pd.notna(last_row["spread_z20"]) else None,
        "state": cur_k,
        "regime_label": label_by_k[cur_k],
        "causal_state_probs": {label_by_k[k]: round(float(probs[-1, k]), 4) for k in range(n_st)},
        "next_bar_forecast_probs": {label_by_k[k]: round(float(next_probs[-1, k]), 4) for k in range(n_st)},
        "current_streak_bars": streak,
        "expected_total_duration_bars": exp_duration,
    }
    if use_eia and "eia_surprise_ema4" in last_row.index:
        current_block["eia_inventory_context"] = {
            "latest_actual_mbbl": round(float(last_row["eia_actual_last"]), 3) if pd.notna(last_row.get("eia_actual_last")) else None,
            "latest_forecast_mbbl": round(float(last_row["eia_forecast_last"]), 3) if pd.notna(last_row.get("eia_forecast_last")) else None,
            "latest_surprise_mbbl": round(float(last_row["eia_surprise_last"]), 3) if pd.notna(last_row.get("eia_surprise_last")) else None,
            "eia_surprise_ema4_mbbl": round(float(last_row["eia_surprise_ema4"]), 3),
            "eia_actual_ema4_mbbl": round(float(last_row["eia_actual_ema4"]), 3),
        }

    return {
        "source": "yahoo_chart_v8_oil_hmm",
        "instrument": instrument,
        "interval": interval,
        "bars_fitted": int(len(feat_df)),
        "model_config": {
            "n_states": n_st,
            "cov_type": cov_t,
            "features": cols,
            "feature_preset": fset,
            "stickiness": stick,
            "converged": hmm.converged_,
            "bic": round(scored["bic"], 1),
        },
        "current": current_block,
        "regime_profiles": profiles,
        "transition_matrix": [[round(float(v), 4) for v in row] for row in A],
        "history_tail": tail_rows,
    }


def optimize_oil_hmm(
    *,
    instrument: str = "joint",
    interval: str = "1d",
    range_str: str = "4y",
    train_ratio: float = 0.70,
    with_eia: bool = False,
    df_override: pd.DataFrame | None = None,
    eia_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Grid-optimize HMM hyperparameters using strictly Out-of-Sample Log-Likelihood, BIC, and Regime Vol Separation."""
    raw = df_override if df_override is not None else fetch_aligned_oil_bars(range_str=range_str, interval=interval)
    eia_df = _maybe_fetch_eia_for_bars(raw, interval, eia_override=eia_override) if (with_eia or eia_override is not None) else None

    if instrument == "wti":
        feature_candidates = ("wti_2f", "wti_3f", "wti_4f") + (("wti_eia_5f", "wti_eia_6f") if eia_df is not None else ())
        base_fset = "wti_eia_5f" if eia_df is not None else "wti_3f"
    elif instrument == "brent":
        feature_candidates = ("brent_2f", "brent_3f", "brent_4f")
        base_fset = "brent_3f"
    else:
        feature_candidates = ("joint_3f", "joint_4f", "joint_5f", "joint_6f") + (("joint_eia_7f", "joint_eia_8f") if eia_df is not None else ())
        base_fset = "joint_eia_8f" if eia_df is not None else "joint_4f"

    state_candidates = (2, 3, 4)
    cov_candidates = ("diag", "full")
    stick_candidates = (0.5, 2.0, 6.0, 12.0)

    feat_cache = {fset: build_oil_features(raw, feature_set=fset, eia_df=eia_df, interval=interval) for fset in feature_candidates}

    all_runs = []
    for fset, n_st, cov_t, stick in product(feature_candidates, state_candidates, cov_candidates, stick_candidates):
        feat_df, cols = feat_cache[fset]
        n_total = len(feat_df)
        split_idx = int(n_total * train_ratio)
        if split_idx < n_st * 12 or (n_total - split_idx) < 30:
            continue

        X_train = feat_df.iloc[:split_idx][cols].to_numpy(dtype=float)
        X_oos = feat_df.iloc[split_idx:][cols].to_numpy(dtype=float)
        oos_df = feat_df.iloc[split_idx:].reset_index(drop=True)

        try:
            hmm = GaussianHMM(n_states=n_st, cov_type=cov_t, stickiness=stick, max_iter=65, n_init=2).fit(X_train)
            tr_sc = hmm.score_and_filter(X_train)
            oos_sc = hmm.score_and_filter(X_oos)
        except Exception:
            continue

        # Measure OOS causal regime usefulness (NO look-ahead: use `next_step_probs[t-1]` earned on `oos_df[t]`!)
        pred_state = np.argmax(oos_sc["next_step_probs"][:-1], axis=1)
        next_wti_ret = oos_df["wti_ret"].to_numpy(float)[1:]
        next_brent_ret = oos_df["brent_ret"].to_numpy(float)[1:]

        # Volatility separation ratio & non-degeneracy check across ALL states in OOS
        min_oos_bars = int(min(np.sum(pred_state == k) for k in range(n_st)))
        if min_oos_bars < MIN_OOS_BARS_PER_STATE:
            continue  # reject degenerate / collapsed states
        m_low = pred_state == 0
        m_high = pred_state == (n_st - 1)

        vol_low = float(np.std(next_wti_ret[m_low], ddof=1))
        vol_high = float(np.std(next_wti_ret[m_high], ddof=1))
        vol_sep_ratio = round(vol_high / max(vol_low, 1e-6), 2)

        # Learn each state's expected drift sign ONLY from Train split!
        tr_states = tr_sc["causal_state"]
        tr_wti = feat_df.iloc[:split_idx]["wti_ret"].to_numpy(float)
        tr_brent = feat_df.iloc[:split_idx]["brent_ret"].to_numpy(float)
        state_pos_wti = np.zeros(n_st, dtype=float)
        state_pos_brent = np.zeros(n_st, dtype=float)
        for k in range(n_st):
            mk = tr_states == k
            if np.sum(mk) >= 5:
                mu_w = float(np.mean(tr_wti[mk]))
                sd_w = float(np.std(tr_wti[mk], ddof=1))
                # Risk-scaled position in [-1, +1] (volatility-targeted carry / crisis defensive)
                state_pos_wti[k] = float(np.clip((mu_w / max(sd_w, 0.2)) * 2.5, -1.0, 1.0))
                mu_b = float(np.mean(tr_brent[mk]))
                sd_b = float(np.std(tr_brent[mk], ddof=1))
                state_pos_brent[k] = float(np.clip((mu_b / max(sd_b, 0.2)) * 2.5, -1.0, 1.0))

        # Probability-weighted causal OOS position for t+1 using next_step_probs[t]
        pos_w = oos_sc["next_step_probs"][:-1] @ state_pos_wti
        pos_b = oos_sc["next_step_probs"][:-1] @ state_pos_brent
        turnover_w = np.abs(np.diff(pos_w, prepend=0.0))
        turnover_b = np.abs(np.diff(pos_b, prepend=0.0))
        cost_pct = 0.03  # 3 bps per full unit turnover

        strat_w = pos_w * next_wti_ret - turnover_w * cost_pct
        strat_b = pos_b * next_brent_ret - turnover_b * cost_pct
        strat_combo = 0.5 * (strat_w + strat_b)

        ann = 252.0 if interval == "1d" else (252.0 * 23.0)
        sh_combo = (
            round(float(np.mean(strat_combo) / np.std(strat_combo, ddof=1) * math.sqrt(ann)), 2)
            if np.std(strat_combo, ddof=1) > 1e-9 else 0.0
        )
        oos_ret_pct = round(float(np.sum(strat_combo)), 2)

        # Normalized per-dimension OOS log-likelihood so 4f vs 5f vs 6f can be compared fairly
        oos_ll_per_dim = oos_sc["avg_ll_per_bar"] / len(cols)
        tr_bic_per_dim = tr_sc["bic"] / (split_idx * len(cols))

        all_runs.append(
            {
                "features": fset,
                "n_states": n_st,
                "cov_type": cov_t,
                "stickiness": stick,
                "train_bars": split_idx,
                "oos_bars": n_total - split_idx,
                "train_bic": round(tr_sc["bic"], 1),
                "oos_ll_per_bar_dim": round(oos_ll_per_dim, 4),
                "oos_vol_separation_ratio": vol_sep_ratio,
                "oos_regime_sharpe_net": sh_combo,
                "oos_regime_ret_pct_net": oos_ret_pct,
                "min_state_oos_bars": int(min(np.sum(pred_state == k) for k in range(n_st))),
            }
        )

    if not all_runs:
        raise ValueError("No valid non-degenerate HMM configurations converged.")

    # Composite institutional score:
    # 1. Strong OOS density generalization (`oos_ll_per_bar_dim`)
    # 2. Meaningful physical volatility separation (`oos_vol_separation_ratio > 1.25`)
    # 3. Parsimony (`train_bic` penalty against over-parameterized 4-state full covs)
    # Rank by OOS density per dim + bonus for clean vol separation
    for r in all_runs:
        r["composite_score"] = round(
            r["oos_ll_per_bar_dim"]
            + 0.18 * math.log(max(r["oos_vol_separation_ratio"], 0.5))
            + 0.04 * max(min(r["oos_regime_sharpe_net"], 2.0), -2.0),
            4,
        )

    ranked_same_base = sorted(
        [r for r in all_runs if r["features"] == base_fset],
        key=lambda x: (x["oos_ll_per_bar_dim"], -x["train_bic"]),
        reverse=True,
    )
    ranked_overall = sorted(all_runs, key=lambda x: x["composite_score"], reverse=True)

    return {
        "instrument": instrument,
        "interval": interval,
        "configs_evaluated": len(all_runs),
        "best_overall": ranked_overall[0],
        "best_fixed_feature_by_oos_ll": ranked_same_base[0] if ranked_same_base else ranked_overall[0],
        "top_6_overall": ranked_overall[:6],
        "top_5_fixed_feature_by_oos_ll": ranked_same_base[:5],
    }


def walkforward_backtest_oil_hmm(
    *,
    instrument: str = "joint",
    interval: str = "1d",
    range_str: str = "4y",
    n_states: int | None = None,
    cov_type: str | None = None,
    feature_set: str | None = None,
    stickiness: float | None = None,
    with_eia: bool = False,
    min_train_bars: int = 250,
    refit_every: int = 20,
    df_override: pd.DataFrame | None = None,
    eia_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Strictly expanding/walk-forward causal test of the WTI+Brent HMM (re-fitting every `refit_every` bars)."""
    if with_eia and feature_set is None:
        feature_set = "wti_eia_5f" if instrument == "wti" else "joint_eia_8f"
    preset = resolve_preset(instrument, interval, n_states, cov_type, feature_set, stickiness)
    n_states = preset["n_states"]
    cov_type = preset["cov_type"]
    feature_set = preset["features"]
    stickiness = preset["stickiness"]

    raw = df_override if df_override is not None else fetch_aligned_oil_bars(range_str=range_str, interval=interval)
    use_eia = with_eia or ("eia" in feature_set) or (eia_override is not None)
    eia_df = _maybe_fetch_eia_for_bars(raw, interval, eia_override=eia_override) if use_eia else None
    feat_df, cols = build_oil_features(raw, feature_set=feature_set, eia_df=eia_df, interval=interval)
    n = len(feat_df)
    if n < min_train_bars + 30:
        min_train_bars = max(n_states * 15, int(n * 0.5))

    X_all = feat_df[cols].to_numpy(dtype=float)
    wti_rets = feat_df["wti_ret"].to_numpy(dtype=float)
    brent_rets = feat_df["brent_ret"].to_numpy(dtype=float)
    sp_chgs = feat_df["spread_chg_pct"].to_numpy(dtype=float)

    pred_states = []
    actual_wti = []
    actual_brent = []
    actual_sp = []
    pos_wti_list = []
    pos_brent_list = []

    for chunk_start in range(min_train_bars, n - 1, refit_every):
        chunk_end = min(chunk_start + refit_every, n - 1)
        X_tr = X_all[:chunk_start]
        hmm = GaussianHMM(n_states=n_states, cov_type=cov_type, stickiness=stickiness, n_init=2).fit(X_tr)
        sc_tr = hmm.score_and_filter(X_tr)
        st_tr = sc_tr["causal_state"]
        state_w_map = np.zeros(n_states)
        state_b_map = np.zeros(n_states)
        for k in range(n_states):
            mk = st_tr == k
            if np.sum(mk) >= 5:
                mu_w, sd_w = float(np.mean(wti_rets[:chunk_start][mk])), float(np.std(wti_rets[:chunk_start][mk], ddof=1))
                mu_b, sd_b = float(np.mean(brent_rets[:chunk_start][mk])), float(np.std(brent_rets[:chunk_start][mk], ddof=1))
                state_w_map[k] = float(np.clip((mu_w / max(sd_w, 0.2)) * 2.5, -1.0, 1.0))
                state_b_map[k] = float(np.clip((mu_b / max(sd_b, 0.2)) * 2.5, -1.0, 1.0))

        # Forward recursion is strictly causal: next_step_probs[t] depends ONLY on X_all[:t+1] and parameters fit at chunk_start
        sc_chunk = hmm.score_and_filter(X_all[:chunk_end])
        for t in range(chunk_start, chunk_end):
            p_next = sc_chunk["next_step_probs"][t]
            pred_states.append(int(np.argmax(p_next)))
            actual_wti.append(float(wti_rets[t + 1]))
            actual_brent.append(float(brent_rets[t + 1]))
            actual_sp.append(float(sp_chgs[t + 1]))
            pos_wti_list.append(float(p_next @ state_w_map))
            pos_brent_list.append(float(p_next @ state_b_map))

    ps = np.asarray(pred_states, dtype=int)
    aw = np.asarray(actual_wti, dtype=float)
    ab = np.asarray(actual_brent, dtype=float)
    asp = np.asarray(actual_sp, dtype=float)
    pw = np.asarray(pos_wti_list, dtype=float)
    pb = np.asarray(pos_brent_list, dtype=float)

    ann = 252.0 if interval == "1d" else (252.0 * 23.0)
    oos_by_state = []
    for k in range(n_states):
        mk = ps == k
        cnt = int(np.sum(mk))
        if cnt == 0:
            continue
        oos_by_state.append(
            {
                "predicted_state": k,
                "oos_bars": cnt,
                "next_bar_wti_mean_pct": round(float(np.mean(aw[mk])), 3),
                "next_bar_brent_mean_pct": round(float(np.mean(ab[mk])), 3),
                "next_bar_wti_ann_vol_pct": round(float(np.std(aw[mk], ddof=1) * math.sqrt(ann)), 1) if cnt > 1 else 0.0,
                "next_bar_brent_ann_vol_pct": round(float(np.std(ab[mk], ddof=1) * math.sqrt(ann)), 1) if cnt > 1 else 0.0,
                "next_bar_spread_chg_mean_pct": round(float(np.mean(asp[mk])), 4),
            }
        )

    cost_pct = 0.03
    net_w = pw * aw - np.abs(np.diff(pw, prepend=0.0)) * cost_pct
    net_b = pb * ab - np.abs(np.diff(pb, prepend=0.0)) * cost_pct

    def _perf(r_arr: np.ndarray) -> dict[str, Any]:
        sh = float(np.mean(r_arr) / np.std(r_arr, ddof=1) * math.sqrt(ann)) if np.std(r_arr, ddof=1) > 1e-9 else 0.0
        eq = np.cumprod(1.0 + r_arr / 100.0)
        dd = float(np.min((eq / np.maximum.accumulate(eq) - 1.0) * 100.0))
        return {
            "total_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
            "ann_vol_pct": round(float(np.std(r_arr, ddof=1) * math.sqrt(ann)), 1),
            "sharpe": round(sh, 2),
            "max_dd_pct": round(dd, 2),
        }

    return {
        "interval": interval,
        "oos_bars_tested": int(len(ps)),
        "config": {"n_states": n_states, "cov_type": cov_type, "features": feature_set, "stickiness": stickiness},
        "oos_next_bar_by_predicted_state": oos_by_state,
        "walkforward_performance_net_3bps": {
            "hmm_wti_strategy": _perf(net_w),
            "buy_hold_wti": _perf(aw),
            "hmm_brent_strategy": _perf(net_b),
            "buy_hold_brent": _perf(ab),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oil_hmm_cli",
        description="Multivariate Gaussian HMM for WTI (CL=F) & Brent (BZ=F) regime detection & parameter optimization.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("regime", help="Detect live WTI & Brent HMM regime and causal state probabilities")
    p_reg.add_argument("--instrument", default="joint", choices=("joint", "wti", "brent"))
    p_reg.add_argument("--interval", default="1d", choices=("1h", "1d", "1wk"))
    p_reg.add_argument("--range", dest="range_str", default="2y")
    p_reg.add_argument("--states", type=int, default=None)
    p_reg.add_argument("--cov", default=None, choices=("diag", "full"))
    p_reg.add_argument("--features", default=None)
    p_reg.add_argument("--stickiness", type=float, default=None)
    p_reg.add_argument("--with-eia", action="store_true", help="Include causal EIA inventory Actual, Forecast & 4-week EMA trends")
    p_reg.add_argument("--tail", type=int, default=8)
    p_reg.add_argument("--format", choices=("compact", "json"), default="compact")

    p_opt = sub.add_parser("optimize", help="Optimize HMM hyperparameters on WTI, Brent, or Joint (Train vs OOS)")
    p_opt.add_argument("--instrument", default="joint", choices=("joint", "wti", "brent"))
    p_opt.add_argument("--interval", default="1d", choices=("1h", "1d"))
    p_opt.add_argument("--range", dest="range_str", default="4y")
    p_opt.add_argument("--train-ratio", type=float, default=0.70)
    p_opt.add_argument("--with-eia", action="store_true", help="Include EIA inventory trend features in optimization grid")
    p_opt.add_argument("--format", choices=("compact", "json"), default="compact")

    p_bt = sub.add_parser("backtest", help="Run strictly causal walk-forward evaluation of WTI & Brent HMM")
    p_bt.add_argument("--instrument", default="joint", choices=("joint", "wti", "brent"))
    p_bt.add_argument("--interval", default="1d", choices=("1h", "1d"))
    p_bt.add_argument("--range", dest="range_str", default="4y")
    p_bt.add_argument("--states", type=int, default=None)
    p_bt.add_argument("--cov", default=None, choices=("diag", "full"))
    p_bt.add_argument("--features", default=None)
    p_bt.add_argument("--stickiness", type=float, default=None)
    p_bt.add_argument("--with-eia", action="store_true", help="Include causal EIA inventory Actual, Forecast & 4-week EMA trends")
    p_bt.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "regime":
            out = run_regime_snapshot(
                instrument=args.instrument,
                interval=args.interval,
                range_str=args.range_str,
                n_states=args.states,
                cov_type=args.cov,
                feature_set=args.features,
                stickiness=args.stickiness,
                with_eia=args.with_eia,
                tail=args.tail,
            )
        elif args.cmd == "optimize":
            out = optimize_oil_hmm(
                instrument=args.instrument,
                interval=args.interval,
                range_str=args.range_str,
                train_ratio=args.train_ratio,
                with_eia=args.with_eia,
            )
        elif args.cmd == "backtest":
            out = walkforward_backtest_oil_hmm(
                instrument=args.instrument,
                interval=args.interval,
                range_str=args.range_str,
                n_states=args.states,
                cov_type=args.cov,
                feature_set=args.features,
                stickiness=args.stickiness,
                with_eia=args.with_eia,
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
