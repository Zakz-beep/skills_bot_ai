"""Standalone read-only Alpaca Options & Stock Snapshot client.

Reads credentials from `.env`, `.env.alpaca`, or environment variables
(`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, `ALPACA_ACCOUNT_ENV`,
`ALPACA_OPTIONS_FEED`, `ALPACA_STOCK_FEED`).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
DATA_URL = "https://data.alpaca.markets"
_PACE_LOCK = threading.Lock()
_LAST_REQUEST = 0.0

INDEX_PROXIES = {
    "SPX": {"proxy": "SPY", "multiplier": 10.0, "name": "S&P 500 Index"},
    "NDX": {"proxy": "QQQ", "multiplier": 40.0, "name": "NASDAQ 100 Index"},
    "NDQ": {"proxy": "QQQ", "multiplier": 40.0, "name": "NASDAQ 100 Index"},
    "VIX": {"proxy": "VIXY", "multiplier": 1.0, "name": "CBOE Volatility Index"},
}


class OptionsDataError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _finite(value: Any) -> float | None:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def load_settings() -> dict[str, str]:
    values: dict[str, str] = {}
    base_dir = Path(__file__).resolve().parent
    for fname in (".env", ".env.alpaca"):
        path = base_dir / fname
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip().startswith(("APCA_", "ALPACA_")):
                    values[key.strip()] = value.strip().strip("\"'")
    for k, v in os.environ.items():
        if k.startswith(("APCA_", "ALPACA_")):
            values[k] = v
    return values


class AlpacaOptionsProvider:
    def __init__(self, session: requests.Session | None = None, config: dict[str, str] | None = None):
        cfg = config or load_settings()
        self.key = cfg.get("APCA_API_KEY_ID", "").strip()
        self.secret = cfg.get("APCA_API_SECRET_KEY", "").strip()
        self.env = cfg.get("ALPACA_ACCOUNT_ENV", "paper").strip().lower() or "paper"
        self.feed = cfg.get("ALPACA_OPTIONS_FEED", "indicative").strip().lower() or "indicative"
        self.stock_feed = cfg.get("ALPACA_STOCK_FEED", "iex").strip().lower() or "iex"
        self.trading_url = (
            "https://api.alpaca.markets" if self.env == "live" else "https://paper-api.alpaca.markets"
        )
        self.session = session or requests.Session()
        self._contracts_cache: tuple[Any, ...] | None = None

    def _get(self, base: str, path: str, params: dict[str, Any], deadline: float) -> dict[str, Any]:
        global _LAST_REQUEST
        if not self.key or not self.secret:
            raise OptionsDataError(
                "Alpaca credentials missing. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in .env or environment.",
                503,
            )
        headers = {"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret}
        for attempt in range(4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OptionsDataError("Alpaca options request timed out.", 504)
            with _PACE_LOCK:
                wait = _LAST_REQUEST + 0.31 - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                _LAST_REQUEST = time.monotonic()
            try:
                resp = self.session.get(
                    f"{base}{path}",
                    headers=headers,
                    params=params,
                    timeout=(min(8.0, remaining), min(20.0, remaining)),
                )
            except requests.RequestException as exc:
                raise OptionsDataError(
                    "Alpaca network request failed. Credentials and response bodies are not logged.", 502
                ) from exc
            if resp.status_code == 429 and attempt < 3:
                time.sleep(min(2.0 * (attempt + 1), max(0.2, deadline - time.monotonic())))
                continue
            if resp.status_code in (401, 403):
                raise OptionsDataError(f"Alpaca auth/feed rejected ({resp.status_code}).", resp.status_code)
            if resp.status_code >= 400:
                raise OptionsDataError(f"Alpaca options request failed ({resp.status_code}).", 502)
            return resp.json()
        raise OptionsDataError("Alpaca rate limit exceeded.", 503)

    def _pages(self, base: str, path: str, params: dict[str, Any], field: str, deadline: float) -> list[Any]:
        items, query = [], dict(params)
        for _ in range(120):
            payload = self._get(base, path, query, deadline)
            items.append(payload.get(field) or ([] if field == "option_contracts" else {}))
            token = payload.get("next_page_token")
            if not token:
                return items
            query["page_token"] = token
        raise OptionsDataError("Alpaca pagination incomplete.", 502)

    def load(
        self,
        symbol: str,
        *,
        min_dte: int = 0,
        max_dte: int = 60,
        refresh: bool = False,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        raw_symbol = symbol.strip().upper()
        proxy_info = INDEX_PROXIES.get(raw_symbol)
        if proxy_info:
            fetch_symbol = str(proxy_info["proxy"])
            multiplier = float(proxy_info["multiplier"])
            display_symbol = "NDX" if raw_symbol == "NDQ" else raw_symbol
        else:
            fetch_symbol = raw_symbol
            multiplier = 1.0
            display_symbol = raw_symbol
            if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", raw_symbol):
                raise OptionsDataError(
                    "Invalid US stock/ETF or index proxy symbol (use SPY, QQQ, NVDA, SPX, NDX, VIX).", 422
                )

        if not (0 <= min_dte <= max_dte <= 90):
            raise OptionsDataError("Expiry bounds must satisfy 0 <= min_dte <= max_dte <= 90.", 422)

        now = datetime.now(timezone.utc)
        today = now.astimezone(NY).date()
        start_date = today + timedelta(days=min_dte)
        end_date = today + timedelta(days=max_dte)
        dl = min(deadline, time.monotonic() + 80) if deadline is not None else time.monotonic() + 80

        stock = self._get(DATA_URL, f"/v2/stocks/{fetch_symbol}/snapshot", {"feed": self.stock_feed}, dl)
        spot, spot_time, spot_basis = None, None, None
        for key, price_field in [("latestTrade", "p"), ("dailyBar", "c"), ("prevDailyBar", "c")]:
            item = stock.get(key) or {}
            price, stamp = _finite(item.get(price_field)), _timestamp(item.get("t"))
            if price and price > 0 and stamp and stamp <= now + timedelta(minutes=1):
                spot, spot_time, spot_basis = price, stamp.isoformat(), key
                break
        if spot is None:
            raise OptionsDataError("Alpaca underlying price/timestamp unavailable.", 502)
        if multiplier != 1.0:
            spot = round(spot * multiplier, 2)

        filters = {
            "underlying_symbols": fetch_symbol,
            "status": "active",
            "expiration_date_gte": str(start_date),
            "expiration_date_lte": str(end_date),
            "limit": 10000,
        }
        cache_key = (fetch_symbol, str(start_date), str(end_date))
        if (
            not refresh
            and self._contracts_cache
            and self._contracts_cache[0] == cache_key
            and time.monotonic() - self._contracts_cache[1] < 900
        ):
            contracts = self._contracts_cache[2]
        else:
            pages = self._pages(self.trading_url, "/v2/options/contracts", filters, "option_contracts", dl)
            contracts = {c["symbol"]: c for page in pages for c in page if c.get("symbol")}
            self._contracts_cache = (cache_key, time.monotonic(), contracts)

        if not contracts:
            raise OptionsDataError(f"No Alpaca contracts for {display_symbol} within {min_dte}-{max_dte} DTE.", 404)

        pages = self._pages(
            DATA_URL,
            f"/v1beta1/options/snapshots/{fetch_symbol}",
            {
                "feed": self.feed,
                "expiration_date_gte": str(start_date),
                "expiration_date_lte": str(end_date),
                "limit": 1000,
            },
            "snapshots",
            dl,
        )
        snapshots = {k: v for page in pages for k, v in page.items()}

        rows, excluded = [], Counter()
        for contract_symbol, c in contracts.items():
            snap = snapshots.get(contract_symbol)
            if _finite(c.get("size")) != 100 or c.get("root_symbol") != fetch_symbol:
                excluded["nonstandard_contract"] += 1
                continue
            oi, strike = _finite(c.get("open_interest")), _finite(c.get("strike_price"))
            oi_date = c.get("open_interest_date")
            try:
                oi_day = datetime.strptime(oi_date, "%Y-%m-%d").date()
                expiry = datetime.strptime(c["expiration_date"], "%Y-%m-%d").date()
            except (TypeError, ValueError, KeyError):
                excluded["missing_date"] += 1
                continue
            if not start_date <= expiry <= end_date or oi_day > today or (today - oi_day).days > 7:
                excluded["outdated_or_invalid_date"] += 1
                continue
            if expiry == today and now.astimezone(NY).hour >= 16:
                excluded["expiry_after_close"] += 1
                continue
            if oi is None or oi < 10 or not oi.is_integer() or strike is None or strike <= 0:
                excluded["missing_or_low_oi"] += 1
                continue
            if not isinstance(snap, dict):
                excluded["missing_snapshot"] += 1
                continue
            q = snap.get("latestQuote") or {}
            bid, ask, qt = _finite(q.get("bp")), _finite(q.get("ap")), _timestamp(q.get("t"))
            if bid is None or ask is None or bid <= 0 or ask < bid or qt is None or (now - qt) > timedelta(days=7):
                excluded["invalid_or_old_quote"] += 1
                continue
            iv = _finite(snap.get("impliedVolatility"))
            if iv is None or not (0.01 <= iv <= 5.0):
                excluded["missing_iv"] += 1
                continue
            if c.get("type") not in ("call", "put"):
                excluded["invalid_type"] += 1
                continue

            rows.append(
                {
                    "contract_symbol": contract_symbol,
                    "strike": round(strike * multiplier, 2) if multiplier != 1.0 else strike,
                    "openinterest": int(oi),
                    "bid": round(bid * multiplier, 4) if multiplier != 1.0 else bid,
                    "ask": round(ask * multiplier, 4) if multiplier != 1.0 else ask,
                    "impliedvolatility": iv,
                    "expiry": str(expiry),
                    "option_type": c["type"],
                    "quote_timestamp": qt.isoformat(),
                }
            )

        if not rows:
            raise OptionsDataError("No eligible Alpaca option contracts with valid OI, IV, and quotes.", 404)

        chains = {}
        for exp in sorted({r["expiry"] for r in rows}):
            chains[exp] = tuple(
                pd.DataFrame([r for r in rows if r["expiry"] == exp and r["option_type"] == kind])
                for kind in ("call", "put")
            )
        quote_dates = [r["quote_timestamp"] for r in rows]
        provenance = {
            "provider": "alpaca",
            "feed": self.feed,
            "stock_feed": self.stock_feed,
            "symbol": display_symbol,
            "spot_timestamp": spot_time,
            "spot_basis": spot_basis,
            "quote_newest": max(quote_dates),
            "eligible_contracts": len(rows),
            "excluded": dict(excluded),
            "is_index_proxy": proxy_info is not None,
        }
        return {"spot": spot, "chains": chains, "provenance": provenance, "asof_date": today}
