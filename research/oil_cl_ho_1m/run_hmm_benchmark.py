#!/usr/bin/env python3
"""Objective Multi-Model OOS Benchmark: Latest HMM (M4) vs Industry & ML Benchmarks.

Reads cl_ho_daily_merged.csv strictly read-only. Never touches the git repository.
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
from scipy import optimize, stats
from scipy.special import logsumexp
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

IN_CSV = Path(__file__).resolve().parent / "results" / "cl_ho_daily_merged.csv"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def fit_garch11_mle(ret_train: np.ndarray) -> tuple[float, float, float]:
    """Fit GARCH(1,1) by Gaussian MLE on train daily returns."""
    r2 = ret_train ** 2
    var0 = float(np.var(ret_train))

    def neg_loglik(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-10 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.998:
            return 1e12
        n = len(r2)
        h = np.empty(n, dtype=float)
        h[0] = var0
        for i in range(1, n):
            h[i] = max(omega + alpha * r2[i - 1] + beta * h[i - 1], 1e-10)
        return float(0.5 * np.sum(np.log(h) + r2 / h))

    init = np.array([var0 * 0.05, 0.08, 0.87])
    bounds = [(1e-9, var0), (1e-4, 0.4), (0.3, 0.99)]
    res = optimize.minimize(neg_loglik, init, method="L-BFGS-B", bounds=bounds)
    omega, alpha, beta = res.x
    if (alpha + beta) >= 0.998:
        scale = 0.995 / (alpha + beta)
        alpha, beta = alpha * scale, beta * scale
    return float(omega), float(alpha), float(beta)


def roll_garch11(rets: np.ndarray, omega: float, alpha: float, beta: float, init_var: float) -> np.ndarray:
    """Causal 1-step-ahead annualized vol forecast given information up to day t."""
    n = len(rets)
    h = np.empty(n, dtype=float)
    h[0] = init_var
    for i in range(1, n):
        h[i] = max(omega + alpha * (rets[i - 1] ** 2) + beta * h[i - 1], 1e-10)
    # Next-day forecast at end of day t uses rets[t] and h[t]
    h_next = np.maximum(omega + alpha * (rets ** 2) + beta * h, 1e-10)
    return np.sqrt(252.0 * h_next)


def roll_ewma(rets: np.ndarray, lam: float, init_var: float) -> np.ndarray:
    n = len(rets)
    h = np.empty(n, dtype=float)
    h[0] = init_var
    for i in range(1, n):
        h[i] = max(lam * h[i - 1] + (1.0 - lam) * (rets[i - 1] ** 2), 1e-10)
    h_next = np.maximum(lam * h + (1.0 - lam) * (rets ** 2), 1e-10)
    return np.sqrt(252.0 * h_next)


def evaluate_predictions(
    name: str,
    category: str,
    y_vol_oos: np.ndarray,
    y_tail_oos: np.ndarray,
    y_ret_oos: np.ndarray,
    pred_vol_oos: np.ndarray,
    pred_tail_oos: np.ndarray,
    switch_rate_pct: float | None = None,
) -> dict[str, Any]:
    pv = np.clip(pred_vol_oos, 0.03, 3.0)
    pt = np.clip(pred_tail_oos, 1e-4, 1.0 - 1e-4)

    pr, pp = stats.pearsonr(pv, y_vol_oos)
    sr, _ = stats.spearmanr(pv, y_vol_oos)
    ss_res = float(np.sum((y_vol_oos - pv) ** 2))
    ss_tot = float(np.sum((y_vol_oos - np.mean(y_vol_oos)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    qlike = float(np.mean((y_vol_oos ** 2) / (pv ** 2) - np.log((y_vol_oos ** 2) / (pv ** 2)) - 1.0))
    rmse = float(np.sqrt(np.mean((y_vol_oos - pv) ** 2)))

    auc = float(roc_auc_score(y_tail_oos, pt))
    brier = float(brier_score_loss(y_tail_oos, pt))

    # Economic Utility: Vol-Targeted Portfolio (Target = 20% ann vol, cap 0.1x..1.5x, net 2 bps turnover)
    w = np.clip(0.20 / pv, 0.10, 1.50)
    turn = np.abs(np.diff(np.concatenate([[0.0], w])))
    port_ret = w * y_ret_oos - 0.0002 * turn
    cum = np.cumprod(1.0 + port_ret)
    mu = float(np.mean(port_ret))
    sd = float(np.std(port_ret, ddof=1))
    realized_vol = sd * math.sqrt(252.0)
    vol_track_err = abs(realized_vol - 0.20) * 100.0
    sharpe = (mu / sd) * math.sqrt(252.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min(cum / peak - 1.0)) * 100.0

    return {
        "model": name,
        "category": category,
        "vol_pearson_r": round(float(pr), 3),
        "vol_spearman_rho": round(float(sr), 3),
        "vol_r2": round(float(r2), 3),
        "vol_qlike": round(qlike, 4),
        "vol_rmse_pct": round(rmse * 100.0, 2),
        "tail_roc_auc": round(auc, 3),
        "tail_brier": round(brier, 4),
        "vt_sharpe": round(float(sharpe), 2),
        "vt_max_dd_pct": round(max_dd, 2),
        "vt_realized_vol_pct": round(realized_vol * 100.0, 2),
        "vt_tracking_err_pct": round(vol_track_err, 2),
        "switch_rate_pct": round(switch_rate_pct, 1) if switch_rate_pct is not None else None,
    }


def main() -> None:
    df = pd.read_csv(IN_CSV)
    df = df.sort_values("trade_date").reset_index(drop=True)

    # M4 Smoothed features
    df["ret_cl_ema3"] = df["ret_cl"].ewm(span=3, adjust=False).mean()
    df["log_rv_5m_ema3"] = df["log_rv_5m"].ewm(span=3, adjust=False).mean()
    df["rs_skew_ema3"] = df["rs_skew"].ewm(span=3, adjust=False).mean()
    df["real_vol_z_ema3"] = df["real_vol_z"].ewm(span=3, adjust=False).mean()

    # HAR-RV features (1d, 5d MA, 22d MA of log RV_5m)
    df["har_1d"] = df["log_rv_5m"]
    df["har_5d"] = df["log_rv_5m"].rolling(5).mean()
    df["har_22d"] = df["log_rv_5m"].rolling(22).mean()

    # Non-parametric rolling 252d quantile bin on rv_5m_ann
    q_rank = df["rv_5m_ann"].rolling(252, min_periods=60).apply(lambda s: stats.percentileofscore(s, s.iloc[-1]) / 100.0, raw=False)
    df["q_bin"] = np.clip((q_rank * 4.0).fillna(1.0).astype(int), 0, 3)

    # First compute GARCH(1,1) & EWMA on the clean ret_cl series up to train end
    df_pre = df.dropna(subset=["ret_cl"]).reset_index(drop=True)
    tr_pre = df_pre["trade_date"] < "2025-01-01"
    rets_tr_pre = df_pre.loc[tr_pre, "ret_cl"].values
    omega, alpha, beta = fit_garch11_mle(rets_tr_pre)
    init_v = float(np.var(rets_tr_pre))
    df_pre["garch_vol"] = roll_garch11(df_pre["ret_cl"].values, omega, alpha, beta, init_v)
    df_pre["ewma_vol"] = roll_ewma(df_pre["ret_cl"].values, 0.94, init_v)

    req = [
        "ret_cl", "log_rv_20d", "trend_20d", "rv_5m_ann", "log_rv_5m",
        "ret_cl_ema3", "log_rv_5m_ema3", "rs_skew_ema3", "real_vol_z_ema3",
        "crack_z_20d", "crack_5d_chg", "har_1d", "har_5d", "har_22d",
        "garch_vol", "ewma_vol", "next_rv_5m", "next_ret_cl",
    ]
    d = df_pre.dropna(subset=req).reset_index(drop=True)
    d["y_tail"] = (d["next_ret_cl"].abs() > 0.025).astype(int)

    tr_m = d["trade_date"] < "2025-01-01"
    oos_m = d["trade_date"] >= "2025-01-01"
    y_vol_tr, y_vol_oos = d.loc[tr_m, "next_rv_5m"].values, d.loc[oos_m, "next_rv_5m"].values
    y_tail_tr, y_tail_oos = d.loc[tr_m, "y_tail"].values, d.loc[oos_m, "y_tail"].values
    y_ret_oos = d.loc[oos_m, "next_ret_cl"].values

    print(f"[Benchmark] Train N={int(tr_m.sum())}, OOS N={int(oos_m.sum())}, OOS Tail Base Rate={y_tail_oos.mean()*100:.1f}%")
    results = []

    # Helper for discrete cluster/HMM mapping
    def eval_discrete_hmm(feat_cols: list[str], sort_col: str, name: str, cat: str, use_gmm: bool = False) -> None:
        sc = StandardScaler()
        X_tr = np.clip(sc.fit_transform(d.loc[tr_m, feat_cols].values), -5.0, 5.0)
        X_full = np.clip(sc.transform(d[feat_cols].values), -5.0, 5.0)
        if not use_gmm:
            raw_m = fit_best_hmm(X_tr, n_components=4)
            probs_raw_tr = causal_forward_filter(raw_m, X_tr)
            probs_raw_full = causal_forward_filter(raw_m, X_full)
        else:
            raw_m = GaussianMixture(n_components=4, covariance_type="diag", n_init=5, random_state=42)
            raw_m.fit(X_tr)
            probs_raw_tr = raw_m.predict_proba(X_tr)
            probs_raw_full = raw_m.predict_proba(X_full)

        tr_tmp = d.loc[tr_m].copy()
        tr_tmp["_s"] = probs_raw_tr.argmax(axis=1)
        order = tr_tmp.groupby("_s")[sort_col].mean().sort_values().index.tolist()
        for k in range(4):
            if k not in order:
                order.append(k)
        probs_full = probs_raw_full[:, order]
        states_full = probs_full.argmax(axis=1)

        tr_tmp["_s_sorted"] = states_full[tr_m.values]
        state_rv = np.array([
            float(tr_tmp.loc[tr_tmp["_s_sorted"] == k, "next_rv_5m"].mean()) if (tr_tmp["_s_sorted"] == k).any() else float(y_vol_tr.mean())
            for k in range(4)
        ])
        state_tail = np.array([
            float(tr_tmp.loc[tr_tmp["_s_sorted"] == k, "y_tail"].mean()) if (tr_tmp["_s_sorted"] == k).any() else float(y_tail_tr.mean())
            for k in range(4)
        ])
        pv_oos = probs_full[oos_m.values] @ state_rv
        pt_oos = probs_full[oos_m.values] @ state_tail
        st_oos = pd.Series(states_full[oos_m.values])
        sw = float((st_oos != st_oos.shift(1)).mean() * 100.0)
        results.append(evaluate_predictions(name, cat, y_vol_oos, y_tail_oos, y_ret_oos, pv_oos, pt_oos, switch_rate_pct=sw))

    m4_feats = ["ret_cl_ema3", "log_rv_5m_ema3", "rs_skew_ema3", "real_vol_z_ema3", "crack_z_20d", "crack_5d_chg"]
    m1_feats = ["ret_cl", "log_rv_20d", "trend_20d"]

    # 1. Latest HMM (M4)
    eval_discrete_hmm(m4_feats, "rv_5m_ann", "Latest HMM (M4: CL+HO EMA3)", "HMM (Proposed)")
    # 2. Classic HMM (M1)
    eval_discrete_hmm(m1_feats, "rv_20d_ann", "Classic HMM (M1: Daily OHLC)", "HMM (Baseline)")
    # 3. Static GMM (no Markov transitions, same features as M4)
    eval_discrete_hmm(m4_feats, "rv_5m_ann", "Static GMM (Same Feats, No Markov)", "Clustering", use_gmm=True)

    # 4. HAR-RV (Corsi 2009)
    har_cols = ["har_1d", "har_5d", "har_22d"]
    har_reg = Ridge(alpha=1.0).fit(d.loc[tr_m, har_cols].values, np.log(y_vol_tr))
    tr_pred_log = har_reg.predict(d.loc[tr_m, har_cols].values)
    smear_har = float(np.mean(np.exp(np.log(y_vol_tr) - tr_pred_log)))
    pv_har = np.exp(har_reg.predict(d.loc[oos_m, har_cols].values)) * smear_har
    har_clf = LogisticRegression().fit(d.loc[tr_m, har_cols].values, y_tail_tr)
    pt_har = har_clf.predict_proba(d.loc[oos_m, har_cols].values)[:, 1]
    results.append(evaluate_predictions("HAR-RV (Corsi 2009 Econometric)", "Econometric RV", y_vol_oos, y_tail_oos, y_ret_oos, pv_har, pt_har))

    # 5. GARCH(1,1) MLE
    g_tr = d.loc[tr_m, ["garch_vol"]].values
    g_oos = d.loc[oos_m, ["garch_vol"]].values
    g_clf = LogisticRegression().fit(g_tr, y_tail_tr)
    pt_g = g_clf.predict_proba(g_oos)[:, 1]
    # Scale GARCH daily vol to match RV_5m train mean ratio slightly? No — raw GARCH unbiased test + report raw
    results.append(evaluate_predictions("GARCH(1,1) MLE", "Econometric GARCH", y_vol_oos, y_tail_oos, y_ret_oos, g_oos.flatten(), pt_g))

    # 6. EWMA RiskMetrics (lambda=0.94)
    e_tr = d.loc[tr_m, ["ewma_vol"]].values
    e_oos = d.loc[oos_m, ["ewma_vol"]].values
    e_clf = LogisticRegression().fit(e_tr, y_tail_tr)
    pt_e = e_clf.predict_proba(e_oos)[:, 1]
    results.append(evaluate_predictions("EWMA RiskMetrics (lam=0.94)", "Institutional Vol", y_vol_oos, y_tail_oos, y_ret_oos, e_oos.flatten(), pt_e))

    # 7. Supervised ML: Ridge + Logistic (same 6 M4 features)
    sc_ml = StandardScaler()
    Xm_tr = np.clip(sc_ml.fit_transform(d.loc[tr_m, m4_feats].values), -5.0, 5.0)
    Xm_oos = np.clip(sc_ml.transform(d.loc[oos_m, m4_feats].values), -5.0, 5.0)
    r_reg = Ridge(alpha=10.0).fit(Xm_tr, np.log(y_vol_tr))
    smear_r = float(np.mean(np.exp(np.log(y_vol_tr) - r_reg.predict(Xm_tr))))
    pv_ridge = np.exp(r_reg.predict(Xm_oos)) * smear_r
    r_clf = LogisticRegression(C=0.5).fit(Xm_tr, y_tail_tr)
    pt_ridge = r_clf.predict_proba(Xm_oos)[:, 1]
    results.append(evaluate_predictions("Supervised ML: Ridge + Logit", "Supervised ML", y_vol_oos, y_tail_oos, y_ret_oos, pv_ridge, pt_ridge))

    # 8. Supervised ML: GradientBoosting + RandomForest (same 6 M4 features)
    gbr = GradientBoostingRegressor(max_depth=2, n_estimators=80, learning_rate=0.05, subsample=0.8, random_state=42)
    gbr.fit(Xm_tr, np.log(y_vol_tr))
    smear_g = float(np.mean(np.exp(np.log(y_vol_tr) - gbr.predict(Xm_tr))))
    pv_gbr = np.exp(gbr.predict(Xm_oos)) * smear_g
    rfc = RandomForestClassifier(n_estimators=250, max_depth=4, min_samples_leaf=15, random_state=42)
    rfc.fit(Xm_tr, y_tail_tr)
    pt_rf = rfc.predict_proba(Xm_oos)[:, 1]
    results.append(evaluate_predictions("Supervised ML: GBM + RF", "Supervised ML", y_vol_oos, y_tail_oos, y_ret_oos, pv_gbr, pt_rf))

    # 9. Naive Persistence (pred = today RV_5m)
    nv_tr = d.loc[tr_m, ["rv_5m_ann"]].values
    nv_oos = d.loc[oos_m, ["rv_5m_ann"]].values
    nv_clf = LogisticRegression().fit(nv_tr, y_tail_tr)
    pt_nv = nv_clf.predict_proba(nv_oos)[:, 1]
    results.append(evaluate_predictions("Naive Persistence (RV_t)", "Naive Baseline", y_vol_oos, y_tail_oos, y_ret_oos, nv_oos.flatten(), pt_nv))

    # 10. Non-parametric Rolling 252d Quantile Rule
    q_tr = d.loc[tr_m]
    q_rv_map = {k: float(q_tr.loc[q_tr["q_bin"] == k, "next_rv_5m"].mean()) for k in range(4)}
    q_tail_map = {k: float(q_tr.loc[q_tr["q_bin"] == k, "y_tail"].mean()) for k in range(4)}
    q_oos_bins = d.loc[oos_m, "q_bin"]
    pv_q = q_oos_bins.map(q_rv_map).values
    pt_q = q_oos_bins.map(q_tail_map).values
    sw_q = float((q_oos_bins != q_oos_bins.shift(1)).mean() * 100.0)
    results.append(evaluate_predictions("Rolling Quantile Rule (4-Bin)", "Heuristic Regime", y_vol_oos, y_tail_oos, y_ret_oos, pv_q, pt_q, switch_rate_pct=sw_q))

    # Compute transparent 0-100 Objective Composite Score across all 10 models
    df_res = pd.DataFrame(results)

    def minmax_score(col: str, higher_better: bool = True) -> np.ndarray:
        vals = df_res[col].values.astype(float)
        mn, mx = float(np.min(vals)), float(np.max(vals))
        if mx - mn < 1e-12:
            return np.full(len(vals), 0.5)
        norm = (vals - mn) / (mx - mn)
        return norm if higher_better else (1.0 - norm)

    s_r2 = minmax_score("vol_r2", True)
    s_ql = minmax_score("vol_qlike", False)
    s_auc = minmax_score("tail_roc_auc", True)
    s_sh = minmax_score("vt_sharpe", True)
    s_te = minmax_score("vt_tracking_err_pct", False)

    comp = 25.0 * s_r2 + 25.0 * s_ql + 25.0 * s_auc + 12.5 * s_sh + 12.5 * s_te
    df_res["composite_score"] = np.round(comp, 1)
    df_res = df_res.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df_res["rank"] = np.arange(1, len(df_res) + 1)

    df_res.to_csv(OUT_DIR / "benchmark_leaderboard.csv", index=False)
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "train_n": int(tr_m.sum()),
        "oos_n": int(oos_m.sum()),
        "oos_tail_event_rate_pct": round(float(y_tail_oos.mean() * 100.0), 2),
        "garch11_train_params": {"omega": omega, "alpha": alpha, "beta": beta},
        "scoring_weights": "25% OOS Vol R2 + 25% OOS QLIKE + 25% OOS Tail ROC-AUC + 12.5% Vol-Target Sharpe + 12.5% Vol-Tracking Error",
        "leaderboard": df_res.to_dict(orient="records"),
    }
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== OBJECTIVE OOS (2025-2026) BENCHMARK LEADERBOARD ===")
    cols_show = ["rank", "model", "composite_score", "vol_r2", "vol_qlike", "tail_roc_auc", "vt_sharpe", "vt_tracking_err_pct", "switch_rate_pct"]
    print(df_res[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
