"""One-shot aggregator CLI for Hermes scheduled Telegram cron briefings.

Combines Macro Regime + Kalman/ORB + Hyperliquid Top Markets + optional Alpaca Options
into a single ultra-compact JSON payload for cron jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_HERE, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import cross_asset_graph_cli
import hyperliquid_cli
import kalman_orb_cli
import macro_cli
from alpaca_options_quant import analyze_all


def build_briefing(
    *,
    options_symbol: str = "SPY",
    orb_symbols: list[str] | None = None,
    hl_top: int = 5,
    include_options: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    try:
        out["macro"] = macro_cli.fetch_macro_snapshot()["regime"]
    except Exception as exc:
        out["macro"] = {"error": str(exc)}

    try:
        g = cross_asset_graph_cli.build_knowledge_graph(short_window=20, long_window=90, min_strength=0.35)
        out["graph_intel"] = {
            "anomalies": g["anomalies"],
            "top_edges": g["edges"][:6],
        }
    except Exception as exc:
        out["graph_intel"] = {"error": str(exc)}

    try:
        mkts = hyperliquid_cli.fetch_markets(top=hl_top, sort_by="volume")
        out["hyperliquid_top"] = mkts["top_markets"]
    except Exception as exc:
        out["hyperliquid_top"] = {"error": str(exc)}

    orb_list = orb_symbols or ["SPY", "BTC"]
    out["kalman_orb"] = {}
    for sym in orb_list:
        try:
            res = kalman_orb_cli.analyze_kalman_orb(sym, interval="5m", orb_minutes=15)
            out["kalman_orb"][sym] = {
                "price": res["last_price"],
                "kf_price": res["kalman"]["kf_price"],
                "kf_z": res["kalman"]["kalman_zscore"],
                "kf_regime": res["kalman"]["kf_regime"],
                "orb_high": res["orb"]["orb_high"],
                "orb_low": res["orb"]["orb_low"],
                "breakout": res["orb"]["breakout_state"],
                "confluence": res["confluence"],
            }
        except Exception as exc:
            out["kalman_orb"][sym] = {"error": str(exc)}

    if include_options:
        try:
            opt = analyze_all(options_symbol, min_dte=0, max_dte=45, top_gex_strikes=3)
            out["options"] = {
                "symbol": options_symbol,
                "spot": opt.get("provenance", {}).get("spot"),
                "gex": (opt.get("gex") or {}).get("summary"),
                "skew": (opt.get("iv_skew") or {}).get("metrics"),
                "term": (opt.get("term_surface") or {}).get("term_summary"),
            }
        except Exception as exc:
            out["options"] = {"symbol": options_symbol, "error": str(exc)}

    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cron_briefing_cli", description="One-shot Hermes cron briefing aggregator.")
    parser.add_argument("--options-symbol", default="SPY")
    parser.add_argument("--orb-symbols", default="SPY,BTC", help="Comma-separated symbols for Kalman+ORB")
    parser.add_argument("--hl-top", type=int, default=5)
    parser.add_argument("--no-options", action="store_true", help="Skip Alpaca options if credentials are not set")
    parser.add_argument("--format", choices=("compact", "json"), default="compact")
    args = parser.parse_args(argv)

    syms = [s.strip() for s in args.orb_symbols.split(",") if s.strip()]
    out = build_briefing(
        options_symbol=args.options_symbol,
        orb_symbols=syms,
        hl_top=args.hl_top,
        include_options=not args.no_options,
    )
    print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
