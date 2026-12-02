"""Token-efficient Yahoo Finance OHLCV & Realized Volatility CLI for AI agents.

Uses Yahoo Finance v8 chart API via `requests` (zero yfinance dependency required).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from typing import Any

import numpy as np
import requests

_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}

_ANNUAL_FACTOR = {
    "1d": 252.0,
    "1wk": 52.0,
    "1mo": 12.0,
    "1h": 252.0 * 6.5,
    "15m": 252.0 * 26.0,
    "5m": 252.0 * 78.0,
}


def _fetch_chart(symbol: str, range_str: str = "3mo", interval: str = "1d") -> dict[str, Any]:
    resp = requests.get(
        _CHART_URL.format(symbol=symbol.strip()),
        params={"range": range_str, "interval": interval, "includePrePost": "false"},
        headers=_HEADERS,
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    chart = data.get("chart") or {}
    if chart.get("error"):
        raise ValueError(str(chart["error"]))
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"No Yahoo Finance data for {symbol}.")
    return results[0]


def fetch_ohlcv(symbol: str, range_str: str = "3mo", interval: str = "1d", tail: int = 15) -> dict[str, Any]:
    res = _fetch_chart(symbol, range_str=range_str, interval=interval)
    meta = res.get("meta") or {}
    stamps = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]

    bars = []
    closes = []
    highs, lows = [], []
    for i, ts in enumerate(stamps):
        o = (quote.get("open") or [None])[i]
        h = (quote.get("high") or [None])[i]
        l = (quote.get("low") or [None])[i]
        c = (quote.get("close") or [None])[i]
        v = (quote.get("volume") or [0])[i]
        if c is None or o is None or h is None or l is None:
            continue
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d" if interval in ("1d", "1wk", "1mo") else "%Y-%m-%dT%H:%MZ")
        closes.append(float(c))
        highs.append(float(h))
        lows.append(float(l))
        bars.append({"t": dt, "o": round(float(o), 4), "h": round(float(h), 4), "l": round(float(l), 4), "c": round(float(c), 4), "v": int(v or 0)})

    if not bars:
        raise ValueError(f"No valid OHLCV bars for {symbol}.")

    c_arr = np.asarray(closes, dtype=float)
    ann = _ANNUAL_FACTOR.get(interval, 252.0)
    rets = np.diff(np.log(np.maximum(c_arr, 1e-12))) if len(c_arr) > 1 else np.array([])
    rv_20 = round(float(np.std(rets[-20:], ddof=1) * math.sqrt(ann) * 100.0), 2) if len(rets) >= 5 else None
    rv_60 = round(float(np.std(rets[-60:], ddof=1) * math.sqrt(ann) * 100.0), 2) if len(rets) >= 20 else None

    period_high = max(highs)
    drawdown_pct = round(((c_arr[-1] / period_high) - 1.0) * 100.0, 2) if period_high > 0 else None
    chg_pct = round(((c_arr[-1] / c_arr[0]) - 1.0) * 100.0, 2) if len(c_arr) > 1 else 0.0

    return {
        "source": "yahoo_chart_v8",
        "symbol": meta.get("symbol", symbol.upper()),
        "currency": meta.get("currency"),
        "exchange": meta.get("exchangeName"),
        "interval": interval,
        "count": len(bars),
        "summary": {
            "last_close": bars[-1]["c"],
            "period_high": round(period_high, 4),
            "period_low": round(min(lows), 4),
            "period_change_pct": chg_pct,
            "drawdown_from_high_pct": drawdown_pct,
            "rv_20_ann_pct": rv_20,
            "rv_60_ann_pct": rv_60,
        },
        "bars_tail": bars[-tail:],
    }


def fetch_quotes(symbols: list[str]) -> dict[str, Any]:
    rows = []
    for sym in symbols:
        try:
            res = _fetch_chart(sym, range_str="5d", interval="1d")
            meta = res.get("meta") or {}
            px = meta.get("regularMarketPrice")
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")
            chg = round(((float(px) / float(prev)) - 1.0) * 100.0, 2) if (px and prev) else None
            rows.append(
                {
                    "symbol": meta.get("symbol", sym.upper()),
                    "price": round(float(px), 4) if px is not None else None,
                    "prev_close": round(float(prev), 4) if prev is not None else None,
                    "chg_pct": chg,
                    "high_52w": meta.get("fiftyTwoWeekHigh"),
                    "low_52w": meta.get("fiftyTwoWeekLow"),
                }
            )
        except Exception as exc:
            rows.append({"symbol": sym.upper(), "error": str(exc)})
    return {"source": "yahoo_chart_v8", "quotes": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yfinance_cli", description="Yahoo Finance OHLCV & Realized Vol CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_o = sub.add_parser("ohlcv", help="Fetch OHLCV bars + realized volatility stats")
    p_o.add_argument("symbol")
    p_o.add_argument("--range", dest="range_str", default="3mo", help="e.g. 5d, 1mo, 3mo, 6mo, 1y, 2y")
    p_o.add_argument("--interval", default="1d", help="e.g. 5m, 15m, 1h, 1d, 1wk")
    p_o.add_argument("--tail", type=int, default=15)
    p_o.add_argument("--format", choices=("compact", "json"), default="compact")

    p_q = sub.add_parser("quote", help="Fetch multi-ticker snapshot quotes")
    p_q.add_argument("symbols", help="Comma-separated symbols e.g. SPY,QQQ,NVDA,BTC-USD")
    p_q.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "ohlcv":
            out = fetch_ohlcv(args.symbol, range_str=args.range_str, interval=args.interval, tail=args.tail)
        elif args.cmd == "quote":
            syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
            out = fetch_quotes(syms)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
