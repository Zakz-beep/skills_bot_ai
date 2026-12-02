"""Pure NumPy/SciPy Alpaca Options quantitative engine for AI agents.

Provides fast, token-efficient computation of:
1. GEX (Gamma Exposure, walls, gamma flip, max pain, regime)
2. IV Skew (25D/10D risk reversals, butterfly, ATM slope & curvature)
3. 3D Term Surface (term structure, standardized IV matrix, calendar arb check)
4. eSSVI (Gatheral-Jacquier arbitrage-free volatility surface calibration)
5. Heston (Albrecher little-trap Lewis quadrature pricer & calibration)
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from alpaca_client import AlpacaOptionsProvider, OptionsDataError

RISK_FREE_RATE = 0.0525

_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 120.0


def _build_gl_grid() -> tuple[np.ndarray, np.ndarray]:
    n1, w1 = np.polynomial.legendre.leggauss(32)
    u1 = 0.5 * (n1 + 1.0) * 12.0
    wt1 = 0.5 * 12.0 * w1

    n2, w2 = np.polynomial.legendre.leggauss(32)
    u2 = 12.0 + 0.5 * (n2 + 1.0) * 68.0
    wt2 = 0.5 * 68.0 * w2

    return np.concatenate([u1, u2]), np.concatenate([wt1, wt2])


_GL_U, _GL_W = _build_gl_grid()


def load_alpaca_snapshot(
    symbol: str,
    *,
    min_dte: int = 0,
    max_dte: int = 60,
    refresh: bool = False,
) -> dict[str, Any]:
    """Load Alpaca options snapshot with a short-lived in-memory TTL cache."""
    key = (symbol.strip().upper(), int(min_dte), int(max_dte))
    now = time.monotonic()
    if not refresh:
        with _CACHE_LOCK:
            entry = _SNAPSHOT_CACHE.get(key)
            if entry is not None and (now - entry[0]) < _CACHE_TTL_SECONDS:
                return entry[1]

    provider = AlpacaOptionsProvider()
    snap = provider.load(symbol, min_dte=min_dte, max_dte=max_dte, refresh=refresh)
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE[key] = (time.monotonic(), snap)
    return snap


# ---------------------------------------------------------------------------
# Vectorized BSM Helpers
# ---------------------------------------------------------------------------

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x * _INV_SQRT_2))


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _bsm_gamma_vec(S: np.ndarray | float, K: np.ndarray, T: np.ndarray, r: float, sigma: np.ndarray) -> np.ndarray:
    sqrt_t = np.sqrt(np.maximum(T, 1e-8))
    vol_sqrt_t = np.maximum(sigma * sqrt_t, 1e-8)
    d1 = (np.log(np.maximum(S, 1e-8) / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return _norm_pdf(d1) / (np.maximum(S, 1e-8) * vol_sqrt_t)


def _bsm_delta_vec(
    S: float,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> np.ndarray:
    sqrt_t = np.sqrt(np.maximum(T, 1e-8))
    vol_sqrt_t = np.maximum(sigma * sqrt_t, 1e-8)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    cdf_d1 = _norm_cdf(d1)
    return np.where(is_call, cdf_d1, cdf_d1 - 1.0)


def _bsm_call_price_vec(F: np.ndarray, K: np.ndarray, T: np.ndarray, r: float, sigma: np.ndarray) -> np.ndarray:
    sqrt_t = np.sqrt(np.maximum(T, 1e-8))
    vol_sqrt_t = np.maximum(sigma * sqrt_t, 1e-8)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    df = np.exp(-r * T)
    return df * (F * _norm_cdf(d1) - K * _norm_cdf(d2))


def _bsm_iv_from_call_vec(
    prices: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    max_iter: int = 25,
) -> np.ndarray:
    df = np.exp(-r * T)
    intrinsic = df * np.maximum(F - K, 0.0)
    upper = df * F
    valid = (prices > intrinsic + 1e-9) & (prices < upper - 1e-9) & (T > 0)

    sigma = np.full_like(prices, 0.25, dtype=float)
    lo = np.full_like(prices, 1e-4, dtype=float)
    hi = np.full_like(prices, 4.0, dtype=float)
    sqrt_t = np.sqrt(np.maximum(T, 1e-8))

    for _ in range(max_iter):
        vol_sqrt_t = np.maximum(sigma * sqrt_t, 1e-8)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        model_p = df * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
        diff = model_p - prices
        vega = df * F * _norm_pdf(d1) * sqrt_t

        lo = np.where(diff < 0, sigma, lo)
        hi = np.where(diff > 0, sigma, hi)

        newton_step = np.where(vega > 1e-8, sigma - diff / np.maximum(vega, 1e-8), 0.5 * (lo + hi))
        in_bounds = (newton_step > lo) & (newton_step < hi)
        sigma = np.where(in_bounds, newton_step, 0.5 * (lo + hi))

    return np.where(valid, sigma, np.nan)


# ---------------------------------------------------------------------------
# Universe Extraction Helpers
# ---------------------------------------------------------------------------


def _extract_contract_arrays(
    snap: dict[str, Any],
    *,
    expiry_filter: str | None = None,
    min_dte: int | None = None,
    max_dte: int | None = None,
) -> dict[str, Any]:
    asof = snap["asof_date"]
    spot = float(snap["spot"])
    chains = snap["chains"]

    strikes, ois, ivs, bids, asks, dtes, ts, is_calls, expiries = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for exp_str, (calls_df, puts_df) in sorted(chains.items()):
        if expiry_filter and exp_str != expiry_filter:
            continue
        exp_date = np.datetime64(exp_str, "D")
        asof_date = np.datetime64(str(asof), "D")
        dte_int = int((exp_date - asof_date) / np.timedelta64(1, "D"))
        if min_dte is not None and dte_int < min_dte:
            continue
        if max_dte is not None and dte_int > max_dte:
            continue
        t_years = max(dte_int, 0.5) / 365.0

        for is_call, df in ((True, calls_df), (False, puts_df)):
            if df is None or df.empty:
                continue
            for row in df.itertuples(index=False):
                iv = getattr(row, "impliedvolatility", None)
                k = getattr(row, "strike", None)
                oi = getattr(row, "openinterest", 0)
                bid = getattr(row, "bid", None)
                ask = getattr(row, "ask", None)
                if iv is None or k is None or not (0.01 <= iv <= 5.0) or k <= 0:
                    continue
                strikes.append(float(k))
                ois.append(int(oi or 0))
                ivs.append(float(iv))
                bids.append(float(bid) if bid is not None else 0.0)
                asks.append(float(ask) if ask is not None else 0.0)
                dtes.append(dte_int)
                ts.append(t_years)
                is_calls.append(is_call)
                expiries.append(exp_str)

    if not strikes:
        raise OptionsDataError("No eligible contracts matched the requested filters.", 404)

    return {
        "spot": spot,
        "asof_date": str(asof),
        "strike": np.asarray(strikes, dtype=float),
        "oi": np.asarray(ois, dtype=float),
        "iv": np.asarray(ivs, dtype=float),
        "bid": np.asarray(bids, dtype=float),
        "ask": np.asarray(asks, dtype=float),
        "dte": np.asarray(dtes, dtype=int),
        "T": np.asarray(ts, dtype=float),
        "is_call": np.asarray(is_calls, dtype=bool),
        "expiry": np.asarray(expiries, dtype=str),
    }


def _select_otm_surface_points(
    arr: dict[str, Any],
    *,
    r: float = RISK_FREE_RATE,
    max_abs_k: float = 0.35,
    max_spread_pct: float = 0.40,
) -> dict[str, np.ndarray]:
    spot = arr["spot"]
    T = arr["T"]
    K = arr["strike"]
    F = spot * np.exp(r * T)
    k = np.log(K / F)
    mid = 0.5 * (arr["bid"] + arr["ask"])
    spread_pct = np.where(mid > 0, (arr["ask"] - arr["bid"]) / mid, 1.0)

    is_otm = np.where(K < F, ~arr["is_call"], arr["is_call"])
    mask = is_otm & (np.abs(k) <= max_abs_k) & (spread_pct <= max_spread_pct)
    if np.sum(mask) < 6:
        mask = is_otm & (np.abs(k) <= max_abs_k)
    if np.sum(mask) < 4:
        raise OptionsDataError("Insufficient OTM contracts to construct volatility surface.", 422)

    return {
        "spot": spot,
        "K": K[mask],
        "F": F[mask],
        "k": k[mask],
        "T": T[mask],
        "dte": arr["dte"][mask],
        "iv": arr["iv"][mask],
        "w": (arr["iv"][mask] ** 2) * T[mask],
        "is_call": arr["is_call"][mask],
        "expiry": arr["expiry"][mask],
        "spread_pct": spread_pct[mask],
        "oi": arr["oi"][mask],
    }


def _provenance_summary(snap: dict[str, Any]) -> dict[str, Any]:
    p = snap.get("provenance", {})
    return {
        "symbol": p.get("symbol"),
        "feed": p.get("feed"),
        "stock_feed": p.get("stock_feed"),
        "spot": snap.get("spot"),
        "spot_timestamp": p.get("spot_timestamp"),
        "quote_newest": p.get("quote_newest"),
        "eligible_contracts": p.get("eligible_contracts"),
        "expiries_count": len(snap.get("chains", {})),
        "is_index_proxy": p.get("is_index_proxy", False),
    }


# ---------------------------------------------------------------------------
# 1. GEX (Gamma Exposure)
# ---------------------------------------------------------------------------


def compute_gex(
    snap: dict[str, Any],
    *,
    expiry: str | None = None,
    min_dte: int | None = None,
    max_dte: int | None = None,
    top_n: int = 8,
    r: float = RISK_FREE_RATE,
) -> dict[str, Any]:
    """Compute BSM Gamma Exposure (USD per 1% move), walls, gamma flip, and max pain."""
    arr = _extract_contract_arrays(snap, expiry_filter=expiry, min_dte=min_dte, max_dte=max_dte)
    spot = arr["spot"]
    K, T, iv, oi, is_call = arr["strike"], arr["T"], arr["iv"], arr["oi"], arr["is_call"]

    gamma = _bsm_gamma_vec(spot, K, T, r, iv)
    sign = np.where(is_call, 1.0, -1.0)
    gex_usd_1pct = sign * gamma * oi * (spot ** 2)

    net_gex = float(np.sum(gex_usd_1pct))
    gross_gex = float(np.sum(np.abs(gex_usd_1pct)))
    call_gex = float(np.sum(gex_usd_1pct[is_call]))
    put_gex = float(np.sum(gex_usd_1pct[~is_call]))

    unique_k = np.unique(K)
    strike_rows = []
    for k_val in unique_k:
        m = K == k_val
        c_g = float(np.sum(gex_usd_1pct[m & is_call]))
        p_g = float(np.sum(gex_usd_1pct[m & ~is_call]))
        c_oi = int(np.sum(oi[m & is_call]))
        p_oi = int(np.sum(oi[m & ~is_call]))
        strike_rows.append(
            {
                "strike": float(k_val),
                "net_gex_usd_1pct": round(c_g + p_g, 2),
                "call_gex_usd_1pct": round(c_g, 2),
                "put_gex_usd_1pct": round(p_g, 2),
                "call_oi": c_oi,
                "put_oi": p_oi,
            }
        )

    call_wall = max(strike_rows, key=lambda x: x["call_gex_usd_1pct"])["strike"]
    put_wall = min(strike_rows, key=lambda x: x["put_gex_usd_1pct"])["strike"]
    largest_abs_strike = max(strike_rows, key=lambda x: abs(x["net_gex_usd_1pct"]))["strike"]
    top_strikes = sorted(strike_rows, key=lambda x: abs(x["net_gex_usd_1pct"]), reverse=True)[:top_n]

    grid = np.linspace(spot * 0.5, spot * 1.5, 101)
    g_matrix = _bsm_gamma_vec(grid[:, None], K[None, :], T[None, :], r, iv[None, :])
    gex_curve = np.sum(sign[None, :] * g_matrix * oi[None, :] * (grid[:, None] ** 2), axis=1)
    crossings = []
    for i in range(len(grid) - 1):
        y1, y2 = gex_curve[i], gex_curve[i + 1]
        if y1 * y2 < 0:
            crossings.append(float(grid[i] - y1 * (grid[i + 1] - grid[i]) / (y2 - y1)))
        elif 0 < i < len(grid) - 1 and y1 == 0 and gex_curve[i - 1] * y2 < 0:
            crossings.append(float(grid[i]))
    gamma_flip = round(min(crossings, key=lambda c: abs(c - spot)), 2) if crossings else None

    unique_exp = sorted(set(arr["expiry"].tolist()))
    max_pain = None
    if len(unique_exp) == 1:
        k_arr = np.asarray([r_["strike"] for r_ in strike_rows], dtype=float)
        c_oi_arr = np.asarray([r_["call_oi"] for r_ in strike_rows], dtype=float)
        p_oi_arr = np.asarray([r_["put_oi"] for r_ in strike_rows], dtype=float)
        call_pay = np.maximum(k_arr[:, None] - k_arr[None, :], 0.0) @ c_oi_arr
        put_pay = np.maximum(k_arr[None, :] - k_arr[:, None], 0.0) @ p_oi_arr
        total_pain = (call_pay + put_pay) * 100.0
        max_pain = float(k_arr[int(np.argmin(total_pain))])

    by_expiry = []
    for exp_str in unique_exp:
        m = arr["expiry"] == exp_str
        by_expiry.append(
            {
                "expiry": exp_str,
                "dte": int(arr["dte"][m][0]),
                "net_gex_usd_1pct": round(float(np.sum(gex_usd_1pct[m])), 2),
                "gross_gex_usd_1pct": round(float(np.sum(np.abs(gex_usd_1pct[m]))), 2),
            }
        )

    regime = "positive_suppression" if net_gex > 0 else ("negative_amplification" if net_gex < 0 else "neutral")

    return {
        "provenance": _provenance_summary(snap),
        "scope": {"expiry": expiry, "expiries_included": unique_exp, "contracts": int(len(K))},
        "summary": {
            "net_gex_usd_1pct": round(net_gex, 2),
            "gross_gex_usd_1pct": round(gross_gex, 2),
            "call_gex_usd_1pct": round(call_gex, 2),
            "put_gex_usd_1pct": round(put_gex, 2),
            "regime": regime,
            "gamma_flip": gamma_flip,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "largest_abs_gex_strike": largest_abs_strike,
            "max_pain": max_pain,
        },
        "top_strikes": top_strikes,
        "by_expiry": by_expiry,
        "assumptions": "Call-positive/put-negative BSM GEX (USD per 1% spot move); not observed dealer inventory.",
    }


# ---------------------------------------------------------------------------
# 2. IV Skew
# ---------------------------------------------------------------------------


def compute_iv_skew(
    snap: dict[str, Any],
    *,
    expiry: str | None = None,
    target_dte: int = 30,
    r: float = RISK_FREE_RATE,
) -> dict[str, Any]:
    """Compute OTM IV skew metrics (ATM IV, 25D/10D risk reversal & butterfly, slope, curve)."""
    arr = _extract_contract_arrays(snap)
    unique_exp = sorted(set(arr["expiry"].tolist()))

    if expiry:
        if expiry not in unique_exp:
            raise OptionsDataError(f"Expiry {expiry} not found in snapshot.", 404)
        chosen_exp = expiry
    else:
        exp_dtes = []
        for e in unique_exp:
            m = arr["expiry"] == e
            exp_dtes.append((e, int(arr["dte"][m][0])))
        candidates = [x for x in exp_dtes if x[1] >= 5] or exp_dtes
        chosen_exp = min(candidates, key=lambda x: abs(x[1] - target_dte))[0]

    exp_arr = _extract_contract_arrays(snap, expiry_filter=chosen_exp)
    otm = _select_otm_surface_points(exp_arr, r=r, max_abs_k=0.40)

    spot = float(otm["spot"])
    K, T, iv, is_call, k = otm["K"], otm["T"], otm["iv"], otm["is_call"], otm["k"]
    order = np.argsort(k)
    K, T, iv, is_call, k = K[order], T[order], iv[order], is_call[order], k[order]

    deltas = _bsm_delta_vec(spot, K, T, r, iv, is_call)
    atm_iv = float(np.interp(0.0, k, iv))

    put_mask = ~is_call
    call_mask = is_call

    def _interp_delta(mask: np.ndarray, target_abs_delta: float) -> float | None:
        if np.sum(mask) < 2:
            return None
        d_abs = np.abs(deltas[mask])
        iv_sub = iv[mask]
        idx = np.argsort(d_abs)
        d_sorted, iv_sorted = d_abs[idx], iv_sub[idx]
        if target_abs_delta < d_sorted[0] - 0.05 or target_abs_delta > d_sorted[-1] + 0.05:
            return None
        return float(np.interp(target_abs_delta, d_sorted, iv_sorted))

    iv_25p = _interp_delta(put_mask, 0.25)
    iv_25c = _interp_delta(call_mask, 0.25)
    iv_10p = _interp_delta(put_mask, 0.10)
    iv_10c = _interp_delta(call_mask, 0.10)

    rr_25d = round((iv_25p - iv_25c) * 100.0, 2) if (iv_25p is not None and iv_25c is not None) else None
    bf_25d = round((0.5 * (iv_25p + iv_25c) - atm_iv) * 100.0, 2) if (iv_25p is not None and iv_25c is not None) else None
    rr_10d = round((iv_10p - iv_10c) * 100.0, 2) if (iv_10p is not None and iv_10c is not None) else None

    near = np.abs(k) <= 0.15
    slope, curvature = None, None
    if np.sum(near) >= 4:
        coeffs = np.polyfit(k[near], iv[near], 2)
        curvature = round(float(2.0 * coeffs[0]), 4)
        slope = round(float(coeffs[1]), 4)

    sample_idx = np.unique(np.linspace(0, len(k) - 1, min(11, len(k))).astype(int))
    curve = [
        {
            "strike": round(float(K[i]), 2),
            "k": round(float(k[i]), 4),
            "delta": round(float(deltas[i]), 3),
            "iv_pct": round(float(iv[i] * 100.0), 2),
        }
        for i in sample_idx
    ]

    return {
        "provenance": _provenance_summary(snap),
        "expiry": chosen_exp,
        "dte": int(exp_arr["dte"][0]),
        "forward": round(float(otm["F"][0]), 2),
        "metrics": {
            "atm_iv_pct": round(atm_iv * 100.0, 2),
            "iv_25p_pct": round(iv_25p * 100.0, 2) if iv_25p is not None else None,
            "iv_25c_pct": round(iv_25c * 100.0, 2) if iv_25c is not None else None,
            "rr_25d_vol_pts": rr_25d,
            "bf_25d_vol_pts": bf_25d,
            "iv_10p_pct": round(iv_10p * 100.0, 2) if iv_10p is not None else None,
            "iv_10c_pct": round(iv_10c * 100.0, 2) if iv_10c is not None else None,
            "rr_10d_vol_pts": rr_10d,
            "atm_slope_dk": slope,
            "atm_curvature_dk2": curvature,
        },
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# 3. 3D Term Surface
# ---------------------------------------------------------------------------

_DEFAULT_K_GRID = [-0.15, -0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10, 0.15]


def compute_term_surface(
    snap: dict[str, Any],
    *,
    k_grid: list[float] | None = None,
    r: float = RISK_FREE_RATE,
) -> dict[str, Any]:
    """Build standardized 3D IV term surface (expiry x log-moneyness) and check calendar arb."""
    arr = _extract_contract_arrays(snap)
    otm = _select_otm_surface_points(arr, r=r, max_abs_k=0.35)
    grid_k = np.asarray(k_grid or _DEFAULT_K_GRID, dtype=float)

    unique_exp = sorted(set(otm["expiry"].tolist()))
    term_structure = []
    iv_matrix = []
    w_matrix = []

    for exp_str in unique_exp:
        m = otm["expiry"] == exp_str
        if np.sum(m) < 3:
            continue
        k_sub = otm["k"][m]
        iv_sub = otm["iv"][m]
        T_val = float(otm["T"][m][0])
        dte_val = int(otm["dte"][m][0])

        idx = np.argsort(k_sub)
        k_s, iv_s = k_sub[idx], iv_sub[idx]
        k_min, k_max = float(k_s[0]), float(k_s[-1])

        atm_iv = (
            float(np.interp(0.0, k_s, iv_s))
            if (k_min <= 0.01 and k_max >= -0.01)
            else float(iv_s[np.argmin(np.abs(k_s))])
        )
        term_structure.append(
            {
                "expiry": exp_str,
                "dte": dte_val,
                "T": round(T_val, 5),
                "atm_iv_pct": round(atm_iv * 100.0, 2),
                "atm_total_var": round((atm_iv ** 2) * T_val, 6),
            }
        )

        row_iv, row_w = [], []
        for kv in grid_k:
            if k_min - 0.005 <= kv <= k_max + 0.005:
                v = float(np.interp(kv, k_s, iv_s))
                row_iv.append(round(v * 100.0, 2))
                row_w.append((v ** 2) * T_val)
            else:
                row_iv.append(None)
                row_w.append(np.nan)
        iv_matrix.append(row_iv)
        w_matrix.append(row_w)

    if len(term_structure) < 2:
        raise OptionsDataError("Need at least 2 expiries with valid OTM quotes for term surface.", 422)

    w_arr = np.asarray(w_matrix, dtype=float)
    arb_violations = 0
    for i in range(w_arr.shape[0] - 1):
        for j in range(w_arr.shape[1]):
            if np.isfinite(w_arr[i, j]) and np.isfinite(w_arr[i + 1, j]):
                if w_arr[i + 1, j] < w_arr[i, j] - 1e-4:
                    arb_violations += 1

    near_iv = term_structure[0]["atm_iv_pct"]
    far_iv = term_structure[-1]["atm_iv_pct"]
    slope = round(far_iv - near_iv, 2)
    regime = "contango" if slope > 0.5 else ("backwardation" if slope < -0.5 else "flat")

    return {
        "provenance": _provenance_summary(snap),
        "term_summary": {
            "expiries_count": len(term_structure),
            "near_atm_iv_pct": near_iv,
            "far_atm_iv_pct": far_iv,
            "term_slope_vol_pts": slope,
            "term_regime": regime,
            "calendar_arb_violations": arb_violations,
        },
        "term_structure": term_structure,
        "k_grid": [round(float(x), 4) for x in grid_k],
        "iv_matrix_pct": iv_matrix,
    }


# ---------------------------------------------------------------------------
# 4. eSSVI (Extended SSVI Arbitrage-Free Surface)
# ---------------------------------------------------------------------------


def _essvi_total_variance(k: np.ndarray, theta: np.ndarray, rho: float, eta: float, gamma: float) -> np.ndarray:
    phi = eta * np.power(np.maximum(theta, 1e-8), -gamma)
    phi_k = phi * k
    return 0.5 * theta * (1.0 + rho * phi_k + np.sqrt((phi_k + rho) ** 2 + (1.0 - rho * rho)))


def calibrate_essvi(
    snap: dict[str, Any],
    *,
    eval_k: list[float] | None = None,
    r: float = RISK_FREE_RATE,
) -> dict[str, Any]:
    """Calibrate Gatheral-Jacquier eSSVI surface with guaranteed calendar & butterfly arb-free bounds."""
    arr = _extract_contract_arrays(snap)
    otm = _select_otm_surface_points(arr, r=r, max_abs_k=0.30)

    expiries = sorted(set(otm["expiry"].tolist()))
    if len(expiries) < 2:
        raise OptionsDataError("eSSVI calibration requires at least 2 expiries.", 422)

    exp_to_idx = {e: i for i, e in enumerate(expiries)}
    slice_idx = np.asarray([exp_to_idx[e] for e in otm["expiry"]], dtype=int)
    k, T, iv_obs = otm["k"], otm["T"], otm["iv"]

    theta_init, T_by_exp, dte_by_exp = [], [], []
    for e in expiries:
        m = otm["expiry"] == e
        j = int(np.argmin(np.abs(otm["k"][m])))
        theta_init.append(float(max(otm["w"][m][j], 1e-5)))
        T_by_exp.append(float(otm["T"][m][0]))
        dte_by_exp.append(int(otm["dte"][m][0]))

    theta_init = np.maximum.accumulate(np.asarray(theta_init, dtype=float))
    dtheta_init = np.maximum(np.diff(theta_init, prepend=0.0), 1e-5)

    x0 = np.concatenate([np.array([-0.4, 0.5, 0.25]), dtheta_init])
    lb = np.concatenate([np.array([-0.95, 0.01, 0.01]), np.full(len(expiries), 1e-6)])
    ub = np.concatenate([np.array([0.95, 0.99, 0.499]), np.full(len(expiries), 2.0)])
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def _unpack(x: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        rho = float(x[0])
        u_eta = float(x[1])
        gamma = float(x[2])
        eta = u_eta * (2.0 / (1.0 + abs(rho)))
        thetas = np.cumsum(x[3:])
        return rho, eta, gamma, thetas

    def _residuals(x: np.ndarray) -> np.ndarray:
        rho, eta, gamma, thetas = _unpack(x)
        w_mod = _essvi_total_variance(k, thetas[slice_idx], rho, eta, gamma)
        iv_mod = np.sqrt(np.maximum(w_mod, 1e-10) / T)
        return (iv_mod - iv_obs) * 100.0

    res = least_squares(_residuals, x0, bounds=(lb, ub), method="trf", max_nfev=250)
    rho, eta, gamma, thetas = _unpack(res.x)

    w_fit = _essvi_total_variance(k, thetas[slice_idx], rho, eta, gamma)
    iv_fit = np.sqrt(np.maximum(w_fit, 1e-10) / T)
    err_bps = (iv_fit - iv_obs) * 10000.0
    rmse_bps = float(np.sqrt(np.mean(err_bps ** 2)))
    mae_bps = float(np.mean(np.abs(err_bps)))
    max_err_bps = float(np.max(np.abs(err_bps)))

    phis = eta * np.power(thetas, -gamma)
    cond1 = np.all(thetas * phis * (1.0 + abs(rho)) <= 4.0 + 1e-9)
    cond2 = np.all(thetas * (phis ** 2) * (1.0 + abs(rho)) <= 4.0 + 1e-9)
    calendar_ok = bool(np.all(np.diff(thetas) >= -1e-12))

    theta_slices = [
        {
            "expiry": exp,
            "dte": dte_by_exp[i],
            "T": round(T_by_exp[i], 5),
            "theta": round(float(thetas[i]), 6),
            "atm_iv_pct": round(float(math.sqrt(thetas[i] / T_by_exp[i]) * 100.0), 2),
        }
        for i, exp in enumerate(expiries)
    ]

    evaluated = None
    if eval_k:
        k_eval = np.asarray(eval_k, dtype=float)
        evaluated = []
        for i, exp in enumerate(expiries):
            w_e = _essvi_total_variance(k_eval, np.full_like(k_eval, thetas[i]), rho, eta, gamma)
            iv_e = np.sqrt(np.maximum(w_e, 1e-10) / T_by_exp[i]) * 100.0
            evaluated.append(
                {
                    "expiry": exp,
                    "dte": dte_by_exp[i],
                    "iv_pct_by_k": {str(round(float(kv), 4)): round(float(ivv), 2) for kv, ivv in zip(k_eval, iv_e)},
                }
            )

    return {
        "provenance": _provenance_summary(snap),
        "params": {
            "rho": round(rho, 4),
            "eta": round(eta, 4),
            "gamma": round(gamma, 4),
        },
        "diagnostics": {
            "contracts_fitted": int(len(k)),
            "expiries_fitted": len(expiries),
            "rmse_iv_bps": round(rmse_bps, 1),
            "mae_iv_bps": round(mae_bps, 1),
            "max_error_bps": round(max_err_bps, 1),
            "calendar_arb_free": calendar_ok,
            "butterfly_arb_free": bool(cond1 and cond2),
            "converged": bool(res.success),
        },
        "theta_term_structure": theta_slices,
        "evaluated": evaluated,
    }


# ---------------------------------------------------------------------------
# 5. Heston Stochastic Volatility (Pure NumPy Lewis / Albrecher Little-Trap)
# ---------------------------------------------------------------------------


def heston_call_prices_vec(
    S: float,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    params: tuple[float, float, float, float, float],
    q: float = 0.0,
) -> np.ndarray:
    """Vectorized Heston European call prices via Lewis (2001) + Albrecher little-trap."""
    v0, kappa, theta, xi, rho = params
    F = S * np.exp((r - q) * T)
    x = np.log(F / K)[:, None]
    T_col = T[:, None]

    u = _GL_U[None, :]
    w = _GL_W[None, :]
    z = u - 0.5j

    iu = 1j * z
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + (xi * xi) * (z * z + iu))
    g = (b - d) / (b + d)
    exp_dT = np.exp(-d * T_col)
    C_h = (kappa * theta / (xi * xi)) * ((b - d) * T_col - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g)))
    D_h = ((b - d) / (xi * xi)) * ((1.0 - exp_dT) / (1.0 - g * exp_dT))
    phi = np.exp(C_h + D_h * v0)

    integrand = np.real(np.exp(1j * u * x) * phi / (u * u + 0.25))
    integral = np.sum(integrand * w, axis=1)

    df = np.exp(-r * T)
    prices = df * (F - (np.sqrt(F * K) / math.pi) * integral)
    return np.maximum(prices, 0.0)


def _sample_heston_universe(otm: dict[str, np.ndarray], max_per_expiry: int = 9) -> dict[str, np.ndarray]:
    indices = []
    for exp in sorted(set(otm["expiry"].tolist())):
        m = np.where(otm["expiry"] == exp)[0]
        m_sorted = m[np.argsort(otm["k"][m])]
        pick = np.unique(np.linspace(0, len(m_sorted) - 1, min(max_per_expiry, len(m_sorted))).astype(int))
        indices.extend(m_sorted[pick].tolist())
    idx = np.asarray(indices, dtype=int)
    return {key: (val[idx] if isinstance(val, np.ndarray) else val) for key, val in otm.items()}


def calibrate_heston(
    snap: dict[str, Any],
    *,
    min_dte: int = 7,
    max_dte: int = 90,
    with_gex: bool = False,
    r: float = RISK_FREE_RATE,
) -> dict[str, Any]:
    """Calibrate 5-parameter Heston model to Alpaca OTM IVs using pure NumPy/SciPy."""
    arr = _extract_contract_arrays(snap, min_dte=min_dte, max_dte=max_dte)
    otm = _select_otm_surface_points(arr, r=r, max_abs_k=0.22)
    samp = _sample_heston_universe(otm, max_per_expiry=9)

    spot = float(samp["spot"])
    K, T, F, iv_obs = samp["K"], samp["T"], samp["F"], samp["iv"]

    atm_var = float(np.median(iv_obs) ** 2)
    x0 = np.array([atm_var, 2.0, atm_var, 0.45, -0.65], dtype=float)
    lb = np.array([0.0025, 0.05, 0.0025, 0.05, -0.95], dtype=float)
    ub = np.array([1.0, 15.0, 1.0, 2.0, 0.95], dtype=float)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    def _residuals(p: np.ndarray) -> np.ndarray:
        params = (float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]))
        c_prices = heston_call_prices_vec(spot, K, T, r, params)
        iv_mod = _bsm_iv_from_call_vec(c_prices, F, K, T, r, max_iter=15)
        bad = ~np.isfinite(iv_mod)
        if np.any(bad):
            iv_mod = np.where(bad, iv_obs + 0.5, iv_mod)
        return (iv_mod - iv_obs) * 100.0

    res = least_squares(_residuals, x0, bounds=(lb, ub), method="trf", max_nfev=60)
    v0, kappa, theta, xi, rho = [float(v) for v in res.x]
    params = (v0, kappa, theta, xi, rho)

    c_fit = heston_call_prices_vec(spot, K, T, r, params)
    iv_fit = _bsm_iv_from_call_vec(c_fit, F, K, T, r, max_iter=20)
    valid = np.isfinite(iv_fit)
    if np.sum(valid) < 3:
        raise OptionsDataError("Heston calibration produced non-finite implied volatilities.", 422)

    err_bps = (iv_fit[valid] - iv_obs[valid]) * 10000.0
    rmse_bps = float(np.sqrt(np.mean(err_bps ** 2)))
    mae_bps = float(np.mean(np.abs(err_bps)))
    feller_lhs = 2.0 * kappa * theta
    feller_rhs = xi * xi

    out: dict[str, Any] = {
        "provenance": _provenance_summary(snap),
        "params": {
            "v0": round(v0, 6),
            "kappa": round(kappa, 4),
            "theta": round(theta, 6),
            "xi": round(xi, 4),
            "rho": round(rho, 4),
            "v0_vol_pct": round(math.sqrt(v0) * 100.0, 2),
            "theta_vol_pct": round(math.sqrt(theta) * 100.0, 2),
        },
        "diagnostics": {
            "contracts_sampled": int(len(K)),
            "valid_iv_points": int(np.sum(valid)),
            "rmse_iv_bps": round(rmse_bps, 1),
            "mae_iv_bps": round(mae_bps, 1),
            "feller_satisfied": bool(feller_lhs > feller_rhs),
            "feller_ratio": round(feller_lhs / max(feller_rhs, 1e-12), 3),
            "converged": bool(res.success),
        },
    }

    if with_gex:
        K_all, T_all, iv_all, oi_all, call_all = (
            arr["strike"],
            arr["T"],
            arr["iv"],
            arr["oi"],
            arr["is_call"],
        )
        sign_all = np.where(call_all, 1.0, -1.0)
        bsm_gex = float(np.sum(sign_all * _bsm_gamma_vec(spot, K_all, T_all, r, iv_all) * oi_all * (spot ** 2)))

        h = spot * 0.0025
        c_up = heston_call_prices_vec(spot + h, K_all, T_all, r, params)
        c_mid = heston_call_prices_vec(spot, K_all, T_all, r, params)
        c_dn = heston_call_prices_vec(spot - h, K_all, T_all, r, params)
        h_gamma = (c_up - 2.0 * c_mid + c_dn) / (h * h)
        heston_gex = float(np.sum(sign_all * h_gamma * oi_all * (spot ** 2)))

        out["gex_comparison"] = {
            "bsm_net_gex_usd_1pct": round(bsm_gex, 2),
            "heston_net_gex_usd_1pct": round(heston_gex, 2),
            "diff_pct": round(((heston_gex - bsm_gex) / abs(bsm_gex)) * 100.0, 2) if abs(bsm_gex) > 1e-6 else None,
        }

    return out


# ---------------------------------------------------------------------------
# 6. All-in-One Analysis (Single Alpaca Fetch)
# ---------------------------------------------------------------------------


def analyze_all(
    symbol: str,
    *,
    min_dte: int = 0,
    max_dte: int = 60,
    target_skew_dte: int = 30,
    top_gex_strikes: int = 6,
    refresh: bool = False,
) -> dict[str, Any]:
    """Run GEX, IV Skew, 3D Term Surface, eSSVI, and Heston from one cached Alpaca fetch."""
    snap = load_alpaca_snapshot(symbol, min_dte=min_dte, max_dte=max_dte, refresh=refresh)

    result: dict[str, Any] = {
        "provenance": _provenance_summary(snap),
    }

    for key, fn in (
        ("gex", lambda: compute_gex(snap, top_n=top_gex_strikes)),
        ("iv_skew", lambda: compute_iv_skew(snap, target_dte=target_skew_dte)),
        ("term_surface", lambda: compute_term_surface(snap)),
        ("essvi", lambda: calibrate_essvi(snap)),
        ("heston", lambda: calibrate_heston(snap, min_dte=max(min_dte, 7), max_dte=max_dte, with_gex=True)),
    ):
        try:
            data = fn()
            data.pop("provenance", None)
            result[key] = data
        except OptionsDataError as exc:
            result[key] = {"error": str(exc), "status": exc.status}
        except Exception as exc:
            result[key] = {"error": str(exc), "status": 500}

    return result
