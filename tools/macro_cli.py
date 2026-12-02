"""Cross-asset macro regime snapshot CLI for AI agents (VIX, 10Y/3M yields, DXY, SPY, GLD, WTI, BTC)."""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yfinance_cli import fetch_quotes

MACRO_BASKET = {
    "^VIX": "VIX (Vol)",
    "^TNX": "US 10Y Yield (%)",
    "^IRX": "US 3M T-Bill (%)",
    "DX-Y.NYB": "DXY Dollar Index",
    "SPY": "S&P 500 ETF",
    "TLT": "20Y+ Treasury ETF",
    "GLD": "Gold ETF",
    "CL=F": "WTI Crude Oil",
    "BTC-USD": "Bitcoin USD",
}


def fetch_macro_snapshot() -> dict:
    data = fetch_quotes(list(MACRO_BASKET.keys()))
    assets = []
    by_sym = {}
    for row in data["quotes"]:
        sym = row["symbol"]
        row["label"] = MACRO_BASKET.get(sym, sym)
        assets.append(row)
        by_sym[sym] = row

    tnx = (by_sym.get("^TNX") or {}).get("price")
    irx = (by_sym.get("^IRX") or {}).get("price")
    spread_10y_3m = round(tnx - irx, 3) if (tnx is not None and irx is not None) else None

    vix = (by_sym.get("^VIX") or {}).get("price")
    vol_regime = (
        "low_vol" if (vix is not None and vix < 15) else ("elevated" if (vix is not None and vix >= 22) else "normal")
    ) if vix is not None else None

    return {
        "source": "yahoo_chart_v8",
        "regime": {
            "vix": vix,
            "vol_regime": vol_regime,
            "us_10y_3m_spread_pct": spread_10y_3m,
            "curve_state": ("inverted" if spread_10y_3m < 0 else "normal") if spread_10y_3m is not None else None,
        },
        "assets": assets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="macro_cli", description="Cross-asset macro regime snapshot.")
    parser.add_argument("--format", choices=("compact", "json"), default="compact")
    args = parser.parse_args(argv)
    try:
        out = fetch_macro_snapshot()
        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
