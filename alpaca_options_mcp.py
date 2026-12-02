"""Zero-dependency stdio MCP server for Alpaca Options quantitative tools."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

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

SERVER_INFO = {"name": "alpaca-options-quant", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "alpaca_options_gex",
        "description": "Compute Alpaca Options BSM Gamma Exposure (USD per 1% move), call/put walls, gamma flip, max pain, and regime.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "min_dte": {"type": "integer", "default": 0},
                "max_dte": {"type": "integer", "default": 45},
                "expiry": {"type": "string"},
                "top_n": {"type": "integer", "default": 8},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "alpaca_options_iv_skew",
        "description": "Compute OTM IV skew metrics: ATM IV, 25D/10D risk reversal & butterfly, ATM slope/curvature, and compact curve.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "expiry": {"type": "string"},
                "target_dte": {"type": "integer", "default": 30},
                "min_dte": {"type": "integer", "default": 0},
                "max_dte": {"type": "integer", "default": 60},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "alpaca_options_term_surface",
        "description": "Build 3D IV term surface (expiry x log-moneyness matrix), ATM term structure, and calendar arbitrage check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "min_dte": {"type": "integer", "default": 0},
                "max_dte": {"type": "integer", "default": 60},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "alpaca_options_essvi",
        "description": "Calibrate Gatheral-Jacquier arbitrage-free eSSVI volatility surface (rho, eta, gamma, theta_t).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "min_dte": {"type": "integer", "default": 0},
                "max_dte": {"type": "integer", "default": 60},
                "eval_k": {"type": "array", "items": {"type": "number"}},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "alpaca_options_heston",
        "description": "Calibrate 5-parameter Heston stochastic volatility model (v0, kappa, theta, xi, rho) + Feller check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "min_dte": {"type": "integer", "default": 7},
                "max_dte": {"type": "integer", "default": 90},
                "with_gex": {"type": "boolean", "default": False},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "alpaca_options_full_analysis",
        "description": "Run GEX, IV Skew, 3D Term Surface, eSSVI, and Heston in one cached Alpaca fetch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "min_dte": {"type": "integer", "default": 0},
                "max_dte": {"type": "integer", "default": 60},
                "target_skew_dte": {"type": "integer", "default": 30},
                "top_gex_strikes": {"type": "integer", "default": 6},
                "refresh": {"type": "boolean", "default": False},
            },
            "required": ["symbol"],
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    symbol = str(args["symbol"])
    refresh = bool(args.get("refresh", False))

    if name == "alpaca_options_full_analysis":
        return analyze_all(
            symbol,
            min_dte=int(args.get("min_dte", 0)),
            max_dte=int(args.get("max_dte", 60)),
            target_skew_dte=int(args.get("target_skew_dte", 30)),
            top_gex_strikes=int(args.get("top_gex_strikes", 6)),
            refresh=refresh,
        )

    min_dte = int(args.get("min_dte", 7 if name == "alpaca_options_heston" else 0))
    max_dte = int(args.get("max_dte", 90 if name == "alpaca_options_heston" else (45 if name == "alpaca_options_gex" else 60)))
    snap = load_alpaca_snapshot(symbol, min_dte=min_dte, max_dte=max_dte, refresh=refresh)

    if name == "alpaca_options_gex":
        return compute_gex(snap, expiry=args.get("expiry"), top_n=int(args.get("top_n", 8)))
    if name == "alpaca_options_iv_skew":
        return compute_iv_skew(snap, expiry=args.get("expiry"), target_dte=int(args.get("target_dte", 30)))
    if name == "alpaca_options_term_surface":
        return compute_term_surface(snap)
    if name == "alpaca_options_essvi":
        return calibrate_essvi(snap, eval_k=args.get("eval_k"))
    if name == "alpaca_options_heston":
        return calibrate_heston(snap, min_dte=min_dte, max_dte=max_dte, with_gex=bool(args.get("with_gex", False)))

    raise OptionsDataError(f"Unknown tool: {name}", 404)


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":"), default=str) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                data = _dispatch_tool(tool_name, tool_args)
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(data, separators=(",", ":"), default=str)}],
                            "isError": False,
                        },
                    }
                )
            except (OptionsDataError, Exception) as exc:
                err_payload = {"error": str(exc), "status": getattr(exc, "status", 500)}
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(err_payload, separators=(",", ":"))}],
                            "isError": True,
                        },
                    }
                )
        elif req_id is not None:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
