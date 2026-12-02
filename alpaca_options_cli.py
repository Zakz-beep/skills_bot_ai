"""Token-efficient CLI for AI agents (Hermes, Claude, Codex) to query Alpaca Options analytics."""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from alpaca_client import OptionsDataError
from alpaca_options_quant import (
    analyze_all,
    calibrate_essvi,
    calibrate_heston,
    compute_gex,
    compute_iv_skew,
    compute_term_surface,
    load_alpaca_snapshot,
)


def _dump(payload: dict, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(payload, indent=2, default=str)
    return json.dumps(payload, separators=(",", ":"), default=str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="alpaca_options_cli",
        description="Fast Alpaca Options quantitative CLI (GEX, IV Skew, 3D Term Surface, eSSVI, Heston).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser, default_min_dte: int = 0, default_max_dte: int = 60) -> None:
        p.add_argument("symbol", help="Underlying US stock/ETF or index proxy (e.g. SPY, QQQ, NVDA, SPX)")
        p.add_argument("--min-dte", type=int, default=default_min_dte, help="Min calendar DTE (default: %(default)s)")
        p.add_argument("--max-dte", type=int, default=default_max_dte, help="Max calendar DTE (default: %(default)s)")
        p.add_argument("--refresh", action="store_true", help="Bypass in-memory snapshot cache")
        p.add_argument("--format", choices=("compact", "json"), default="compact", help="Output format")

    p_gex = sub.add_parser("gex", help="Gamma Exposure, walls, gamma flip, max pain, regime")
    _add_common(p_gex, 0, 45)
    p_gex.add_argument("--expiry", default=None, help="Optional single expiry YYYY-MM-DD")
    p_gex.add_argument("--top", type=int, default=8, help="Top N strikes by |GEX|")

    p_skew = sub.add_parser("skew", help="IV Skew (ATM, 25D/10D RR & BF, slope, curve)")
    _add_common(p_skew, 0, 60)
    p_skew.add_argument("--expiry", default=None, help="Optional single expiry YYYY-MM-DD")
    p_skew.add_argument("--dte", type=int, default=30, help="Target DTE when --expiry is omitted")

    p_surf = sub.add_parser("surface", help="3D IV Term Surface + calendar arb check")
    _add_common(p_surf, 0, 60)

    p_essvi = sub.add_parser("essvi", help="Calibrate arbitrage-free eSSVI surface")
    _add_common(p_essvi, 0, 60)
    p_essvi.add_argument("--eval-k", default=None, help="Comma-separated log-moneyness values, e.g. -0.1,0,0.1")

    p_hest = sub.add_parser("heston", help="Calibrate 5-param Heston model (+ optional Heston vs BSM GEX)")
    _add_common(p_hest, 7, 90)
    p_hest.add_argument("--with-gex", action="store_true", help="Compare BSM vs Heston net GEX")

    p_all = sub.add_parser("analyze", help="Run all 5 models (GEX, Skew, Surface, eSSVI, Heston) in one fetch")
    _add_common(p_all, 0, 60)
    p_all.add_argument("--dte", type=int, default=30, help="Target DTE for IV Skew")
    p_all.add_argument("--top", type=int, default=6, help="Top N strikes for GEX")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "analyze":
            out = analyze_all(
                args.symbol,
                min_dte=args.min_dte,
                max_dte=args.max_dte,
                target_skew_dte=args.dte,
                top_gex_strikes=args.top,
                refresh=args.refresh,
            )
        else:
            snap = load_alpaca_snapshot(
                args.symbol,
                min_dte=args.min_dte,
                max_dte=args.max_dte,
                refresh=args.refresh,
            )
            if args.cmd == "gex":
                out = compute_gex(snap, expiry=args.expiry, top_n=args.top)
            elif args.cmd == "skew":
                out = compute_iv_skew(snap, expiry=args.expiry, target_dte=args.dte)
            elif args.cmd == "surface":
                out = compute_term_surface(snap)
            elif args.cmd == "essvi":
                eval_k = [float(x) for x in args.eval_k.split(",") if x.strip()] if args.eval_k else None
                out = calibrate_essvi(snap, eval_k=eval_k)
            elif args.cmd == "heston":
                out = calibrate_heston(snap, min_dte=args.min_dte, max_dte=args.max_dte, with_gex=args.with_gex)
            else:
                raise OptionsDataError(f"Unknown command: {args.cmd}", 400)

        print(_dump(out, args.format))
        return 0
    except OptionsDataError as exc:
        print(_dump({"error": str(exc), "status": exc.status}, args.format))
        return 1
    except Exception as exc:
        print(_dump({"error": str(exc), "status": 500}, args.format))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
