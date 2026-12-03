"""Cross-Asset Linear & Non-Linear Knowledge Graph CLI for AI agents.

Maps Pearson (linear), OLS beta, Spearman (monotonic), Distance Correlation (general non-linear),
lower-tail co-movement, volatility spillover, and 20d vs 90d regime shifts across multi-asset tickers.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import sys
from typing import Any

import numpy as np
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import yfinance_cli

DEFAULT_UNIVERSE = ["SPY", "QQQ", "^VIX", "TLT", "GLD", "DX-Y.NYB", "CL=F", "BTC-USD"]


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Székely-Rizzo Distance Correlation in [0, 1]; 0 iff statistically independent."""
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
    if denom <= 1e-12:
        return 0.0
    return math.sqrt(max(dcov2_xy, 0.0) / denom)


def _fetch_daily_series(symbol: str, range_str: str = "1y") -> dict[str, float]:
    res = yfinance_cli._fetch_chart(symbol, range_str=range_str, interval="1d")
    stamps = res.get("timestamp") or []
    closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    out: dict[str, float] = {}
    for ts, c in zip(stamps, closes):
        if c is None or not math.isfinite(float(c)) or float(c) <= 0:
            continue
        day = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        out[day] = float(c)
    return out


def build_knowledge_graph(
    symbols: list[str] | None = None,
    *,
    short_window: int = 20,
    long_window: int = 90,
    min_strength: float = 0.25,
    range_str: str = "1y",
    series_map: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Build cross-asset linear & non-linear relationship graph on common trading dates."""
    syms = [s.strip().upper() for s in (symbols or DEFAULT_UNIVERSE) if s.strip()]
    raw_series: dict[str, dict[str, float]] = {}
    errors: dict[str, str] = {}

    for s in syms:
        try:
            data = series_map[s] if (series_map is not None and s in series_map) else _fetch_daily_series(s, range_str=range_str)
            if len(data) >= long_window + 5:
                raw_series[s] = data
            else:
                errors[s] = f"Insufficient history ({len(data)} days)"
        except Exception as exc:
            errors[s] = str(exc)

    active = list(raw_series.keys())
    if len(active) < 2:
        raise ValueError(f"Need at least 2 valid symbols for graph; errors={errors}")

    # Align on exact common dates (no synthetic forward-filling)
    common_dates = sorted(set.intersection(*(set(raw_series[s].keys()) for s in active)))
    if len(common_dates) < max(short_window + 5, 30):
        raise ValueError(f"Insufficient overlapping dates ({len(common_dates)}) across {active}.")

    prices = {s: np.asarray([raw_series[s][d] for d in common_dates], dtype=float) for s in active}
    rets = {s: np.diff(np.log(prices[s])) for s in active}
    n_rets = len(common_dates) - 1
    w_short = min(short_window, n_rets)
    w_long = min(long_window, n_rets)

    nodes = []
    for s in active:
        p = prices[s]
        r_s = rets[s][-w_short:]
        last_px = float(p[-1])
        chg_1d = ((p[-1] / p[-2]) - 1.0) * 100.0
        chg_w = ((p[-1] / p[-1 - w_short]) - 1.0) * 100.0
        rv_ann = float(np.std(r_s, ddof=1) * math.sqrt(252.0) * 100.0)
        mean_p = float(np.mean(p[-w_short:]))
        std_p = float(np.std(p[-w_short:], ddof=1))
        z_20 = (last_px - mean_p) / max(std_p, 1e-9)
        nodes.append(
            {
                "symbol": s,
                "last_price": round(last_px, 4),
                "chg_1d_pct": round(chg_1d, 2),
                f"chg_{w_short}d_pct": round(chg_w, 2),
                "rv_ann_pct": round(rv_ann, 2),
                "zscore_20d": round(z_20, 2),
            }
        )

    edges = []
    regime_shifts = []
    hidden_nonlinear = []

    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            a, b = active[i], active[j]
            ra_s, rb_s = rets[a][-w_short:], rets[b][-w_short:]
            ra_l, rb_l = rets[a][-w_long:], rets[b][-w_long:]

            pear_s = float(np.corrcoef(ra_s, rb_s)[0, 1]) if (np.std(ra_s) > 0 and np.std(rb_s) > 0) else 0.0
            pear_l = float(np.corrcoef(ra_l, rb_l)[0, 1]) if (np.std(ra_l) > 0 and np.std(rb_l) > 0) else 0.0
            spear_s = float(spearmanr(ra_s, rb_s).statistic)
            if not math.isfinite(spear_s):
                spear_s = 0.0
            dcor_s = distance_correlation(ra_s, rb_s)

            # Volatility spillover (|r_a| vs |r_b|) on long window for stability
            abs_a, abs_b = np.abs(ra_l), np.abs(rb_l)
            vol_spill = float(np.corrcoef(abs_a, abs_b)[0, 1]) if (np.std(abs_a) > 0 and np.std(abs_b) > 0) else 0.0

            # Lower-tail co-movement P(r_b < q15 | r_a < q15) on long window
            qa, qb = np.quantile(ra_l, 0.15), np.quantile(rb_l, 0.15)
            mask_a = ra_l <= qa
            tail_down = float(np.mean(rb_l[mask_a] <= qb)) if np.any(mask_a) else 0.0

            beta_ab = float(np.cov(ra_s, rb_s, ddof=1)[0, 1] / max(np.var(ra_s, ddof=1), 1e-12))

            strength = max(abs(pear_s), dcor_s, abs(spear_s))
            delta_r = pear_s - pear_l
            shifted = (abs(delta_r) >= 0.35) or (pear_s * pear_l < 0 and abs(pear_s) >= 0.25 and abs(pear_l) >= 0.25)

            if dcor_s - abs(pear_s) >= 0.15 and dcor_s >= 0.35:
                rel_type = "nonlinear_dominant"
                hidden_nonlinear.append(f"{a}<->{b} (dCor={dcor_s:.2f} vs Pearson={pear_s:+.2f})")
            elif tail_down >= 0.45:
                rel_type = "tail_coupled"
            elif vol_spill >= 0.35 and abs(pear_s) < 0.30:
                rel_type = "vol_coupled"
            else:
                rel_type = "linear_dominant"

            if shifted:
                regime_shifts.append(
                    f"{a}<->{b}: {w_short}d r={pear_s:+.2f} vs {w_long}d r={pear_l:+.2f}"
                )

            if strength >= min_strength or shifted:
                edges.append(
                    {
                        "pair": f"{a}<->{b}",
                        "pearson_short": round(pear_s, 3),
                        "pearson_long": round(pear_l, 3),
                        "spearman": round(spear_s, 3),
                        "distance_corr": round(dcor_s, 3),
                        "vol_spillover": round(vol_spill, 3),
                        "tail_down_prob": round(tail_down, 3),
                        "beta_b_on_a": round(beta_ab, 3),
                        "type": rel_type,
                        "direction": "positive" if pear_s >= 0 else "inverse",
                        "regime_shift": shifted,
                    }
                )

    edges.sort(key=lambda e: max(abs(e["pearson_short"]), e["distance_corr"]), reverse=True)

    return {
        "asof_date": common_dates[-1],
        "common_days": len(common_dates),
        "short_window": w_short,
        "long_window": w_long,
        "nodes": nodes,
        "edges": edges,
        "anomalies": {
            "regime_shifts": regime_shifts,
            "hidden_nonlinear_links": hidden_nonlinear,
        },
        "skipped": errors or None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cross_asset_graph_cli", description="Cross-asset linear & non-linear knowledge graph.")
    parser.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE), help="Comma-separated tickers")
    parser.add_argument("--short-window", type=int, default=20)
    parser.add_argument("--long-window", type=int, default=90)
    parser.add_argument("--min-strength", type=float, default=0.25)
    parser.add_argument("--range", dest="range_str", default="1y")
    parser.add_argument("--format", choices=("compact", "json"), default="compact")
    args = parser.parse_args(argv)

    try:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        out = build_knowledge_graph(
            syms,
            short_window=args.short_window,
            long_window=args.long_window,
            min_strength=args.min_strength,
            range_str=args.range_str,
        )
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
