"""Token-efficient Hyperliquid public Info API CLI for AI agents (OHLCV, markets, funding, L2 book).

Read-only, zero API key required. Supports native perps (BTC, ETH, SOL) and HIP-3 (xyz:TSLA).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import time
from typing import Any

import numpy as np
import requests

INFO_URL = "https://api.hyperliquid.xyz/info"

_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def _post(payload: dict[str, Any], timeout: float = 15.0) -> Any:
    resp = requests.post(INFO_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_candles(coin: str, interval: str = "1h", limit: int = 100, tail: int = 12) -> dict[str, Any]:
    if interval not in _INTERVAL_MS:
        raise ValueError(f"Unsupported interval '{interval}'. Valid: {', '.join(_INTERVAL_MS)}")
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - _INTERVAL_MS[interval] * max(limit, 1)
    raw = _post(
        {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": now_ms},
        }
    )
    if not raw:
        raise ValueError(f"No candle data returned for {coin} ({interval}).")

    candles = []
    closes = []
    for c in raw[-limit:]:
        o, h, l, cl, v = float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])
        ts = datetime.fromtimestamp(int(c["t"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        closes.append(cl)
        candles.append({"t": ts, "o": o, "h": h, "l": l, "c": cl, "v": round(v, 4)})

    closes_arr = np.asarray(closes, dtype=float)
    pct_change = round(((closes_arr[-1] / closes_arr[0]) - 1.0) * 100.0, 2) if len(closes_arr) > 1 else 0.0
    rv_ann_pct = None
    if len(closes_arr) >= 5:
        rets = np.diff(np.log(np.maximum(closes_arr, 1e-12)))
        bars_per_year = (365.0 * 86_400_000.0) / _INTERVAL_MS[interval]
        rv_ann_pct = round(float(np.std(rets, ddof=1) * math.sqrt(bars_per_year) * 100.0), 2)

    return {
        "source": "hyperliquid_info",
        "coin": coin,
        "interval": interval,
        "count": len(candles),
        "summary": {
            "last_close": candles[-1]["c"],
            "period_high": max(x["h"] for x in candles),
            "period_low": min(x["l"] for x in candles),
            "period_change_pct": pct_change,
            "total_volume": round(sum(x["v"] for x in candles), 4),
            "rv_annualized_pct": rv_ann_pct,
        },
        "candles_tail": candles[-tail:],
    }


def fetch_markets(top: int = 20, sort_by: str = "volume") -> dict[str, Any]:
    meta, ctxs = _post({"type": "metaAndAssetCtxs"})
    universe = meta.get("universe", [])
    rows = []
    for asset, ctx in zip(universe, ctxs):
        name = asset.get("name", "")
        mark = float(ctx.get("markPx") or 0.0)
        prev = float(ctx.get("prevDayPx") or 0.0)
        funding = float(ctx.get("funding") or 0.0)
        oi = float(ctx.get("openInterest") or 0.0)
        vol = float(ctx.get("dayNtlVlm") or 0.0)
        chg_pct = round(((mark / prev) - 1.0) * 100.0, 2) if prev > 0 else None
        rows.append(
            {
                "coin": name,
                "mark": mark,
                "chg_24h_pct": chg_pct,
                "funding_1h_bps": round(funding * 10000.0, 4),
                "funding_apr_pct": round(funding * 24.0 * 365.0 * 100.0, 2),
                "oi_notional": round(oi * mark, 2),
                "vol_24h_usd": round(vol, 2),
            }
        )

    key_map = {"volume": "vol_24h_usd", "oi": "oi_notional", "funding": "funding_apr_pct"}
    sort_key = key_map.get(sort_by, "vol_24h_usd")
    rows.sort(key=lambda r: abs(r[sort_key] or 0.0), reverse=True)
    return {"source": "hyperliquid_info", "total_markets": len(rows), "top_markets": rows[:top]}


def fetch_funding(coin: str, limit: int = 24) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - max(limit, 1) * 3_600_000
    raw = _post({"type": "fundingHistory", "coin": coin, "startTime": start_ms, "endTime": now_ms})
    if not raw:
        raise ValueError(f"No funding history for {coin}.")
    history = [
        {
            "t": datetime.fromtimestamp(int(x["time"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "rate_bps": round(float(x["fundingRate"]) * 10000.0, 4),
            "apr_pct": round(float(x["fundingRate"]) * 24.0 * 365.0 * 100.0, 2),
            "premium_bps": round(float(x.get("premium") or 0.0) * 10000.0, 4),
        }
        for x in raw[-limit:]
    ]
    aprs = [h["apr_pct"] for h in history]
    return {
        "source": "hyperliquid_info",
        "coin": coin,
        "count": len(history),
        "latest_apr_pct": aprs[-1],
        "avg_apr_pct": round(float(np.mean(aprs)), 2),
        "history_tail": history[-12:],
    }


def fetch_book(coin: str, depth: int = 8) -> dict[str, Any]:
    raw = _post({"type": "l2Book", "coin": coin})
    levels = raw.get("levels") or [[], []]
    bids = [{"px": float(x["px"]), "sz": float(x["sz"])} for x in levels[0][:depth]]
    asks = [{"px": float(x["px"]), "sz": float(x["sz"])} for x in levels[1][:depth]]
    if not bids or not asks:
        raise ValueError(f"Empty orderbook for {coin}.")
    best_bid, best_ask = bids[0]["px"], asks[0]["px"]
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = round(((best_ask - best_bid) / mid) * 10000.0, 2) if mid > 0 else None
    bid_sz = sum(x["sz"] for x in bids)
    ask_sz = sum(x["sz"] for x in asks)
    imbalance = round((bid_sz - ask_sz) / max(bid_sz + ask_sz, 1e-12), 3)
    return {
        "source": "hyperliquid_info",
        "coin": coin,
        "mid": round(mid, 6),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_bps": spread_bps,
        "top_depth_imbalance": imbalance,
        "bids": bids,
        "asks": asks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hyperliquid_cli", description="Hyperliquid read-only market & OHLCV CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("candles", help="Fetch OHLCV candles & realized vol")
    p_c.add_argument("coin", help="Perp coin e.g. BTC, ETH, SOL, xyz:TSLA")
    p_c.add_argument("--interval", default="1h")
    p_c.add_argument("--limit", type=int, default=100)
    p_c.add_argument("--tail", type=int, default=12)
    p_c.add_argument("--format", choices=("compact", "json"), default="compact")

    p_m = sub.add_parser("markets", help="List top perp markets (price, funding APR, OI, volume)")
    p_m.add_argument("--top", type=int, default=20)
    p_m.add_argument("--sort", choices=("volume", "oi", "funding"), default="volume")
    p_m.add_argument("--format", choices=("compact", "json"), default="compact")

    p_f = sub.add_parser("funding", help="Fetch hourly funding history & APR")
    p_f.add_argument("coin")
    p_f.add_argument("--limit", type=int, default=24)
    p_f.add_argument("--format", choices=("compact", "json"), default="compact")

    p_b = sub.add_parser("book", help="Fetch L2 orderbook snapshot")
    p_b.add_argument("coin")
    p_b.add_argument("--depth", type=int, default=8)
    p_b.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "candles":
            out = fetch_candles(args.coin, interval=args.interval, limit=args.limit, tail=args.tail)
        elif args.cmd == "markets":
            out = fetch_markets(top=args.top, sort_by=args.sort)
        elif args.cmd == "funding":
            out = fetch_funding(args.coin, limit=args.limit)
        elif args.cmd == "book":
            out = fetch_book(args.coin, depth=args.depth)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
