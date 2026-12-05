"""Fetch 2023-2025 EIA Weekly Crude Oil Inventories (Forecast vs Actual) + Official EIA Stock Levels + WTI Prices.

Read-only data pipeline for WTI vs EIA Weekly Petroleum Status Report research.
Outputs clean CSV and compact JSON summary into `research/eia_wti/data/`.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
OUT_DIR = Path(__file__).resolve().parent / "data"

TV_CALENDAR_URL = "https://economic-calendar.tradingview.com/events"
TV_HEADERS = {
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) skills-bot-ai/1.0",
}

EIA_LEAF_URL = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx"
YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def fetch_tv_energy_calendar(start_year: int = 2023, end_year: int = 2025) -> list[dict[str, Any]]:
    """Fetch monthly chunks from TradingView Economic Calendar API for US energy inventory events."""
    session = requests.Session()
    session.headers.update(TV_HEADERS)

    windows: list[tuple[str, str]] = [
        ("2022-12-20T00:00:00.000Z", "2022-12-31T23:59:59.000Z"),
    ]
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            d_start = date(yr, mo, 1)
            if mo == 12:
                d_end = date(yr, 12, 31)
            else:
                d_end = date(yr, mo + 1, 1) - timedelta(days=1)
            windows.append(
                (f"{d_start.isoformat()}T00:00:00.000Z", f"{d_end.isoformat()}T23:59:59.000Z")
            )

    by_id: dict[str, dict[str, Any]] = {}
    target_titles = {
        "EIA Crude Oil Stocks Change",
        "EIA Cushing Crude Oil Stocks Change",
        "EIA Gasoline Stocks Change",
        "EIA Distillate Stocks Change",
        "EIA Refinery Utilization Change",
        "EIA Crude Oil Imports Change",
        "EIA Crude Oil Exports Change",
        "EIA Refinery Crude Runs Change",
        "API Crude Oil Stock Change",
    }

    for w_from, w_to in windows:
        for attempt in range(3):
            resp = session.get(
                TV_CALENDAR_URL,
                params={"from": w_from, "to": w_to, "countries": "US"},
                timeout=20,
            )
            if resp.status_code == 200:
                break
            time.sleep(1.0 * (attempt + 1))
        resp.raise_for_status()
        items = resp.json().get("result") or []
        for item in items:
            title = str(item.get("title") or "").strip()
            if title in target_titles:
                eid = str(item.get("id") or f"{title}_{item.get('date')}")
                by_id[eid] = item
        time.sleep(0.12)

    return list(by_id.values())


def parse_eia_weekly_html(series_code: str) -> pd.DataFrame:
    """Parse official eia.gov LeafHandler weekly table (Thousand Barrels -> Million Barrels)."""
    resp = requests.get(
        EIA_LEAF_URL,
        params={"n": "PET", "s": series_code, "f": "W"},
        headers=YF_HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    html = resp.text

    # Match each <tr ...> containing <td class='B6'>YYYY-Mon</td> followed by pairs of B5 (MM/DD) and B3 (value)
    row_pattern = re.compile(
        r"<td\s+class=['\"]B6['\"][^>]*>\s*(?:&nbsp;)*\s*(\d{4})-[A-Za-z]{3}\s*</td>(.*?)</tr>",
        re.DOTALL | re.IGNORECASE,
    )
    cell_pattern = re.compile(
        r"<td\s+class=['\"]B5['\"][^>]*>(.*?)</td>\s*<td\s+class=['\"]B3['\"][^>]*>(.*?)</td>",
        re.DOTALL | re.IGNORECASE,
    )

    records = []
    for m in row_pattern.finditer(html):
        year_int = int(m.group(1))
        rest = m.group(2)
        for cm in cell_pattern.finditer(rest):
            raw_md = re.sub(r"&nbsp;|\s+", "", cm.group(1))
            raw_val = re.sub(r"&nbsp;|,|\s+", "", cm.group(2))
            if not raw_md or not raw_val or "/" not in raw_md:
                continue
            try:
                mo_s, dy_s = raw_md.split("/")
                wk_date = date(year_int, int(mo_s), int(dy_s))
                val_kbbl = float(raw_val)
                records.append({"week_ending": wk_date.isoformat(), "kbbl": val_kbbl, "mbbl": round(val_kbbl / 1000.0, 3)})
            except ValueError:
                continue

    df = pd.DataFrame(records).drop_duplicates(subset=["week_ending"]).sort_values("week_ending").reset_index(drop=True)
    return df


def assemble_eia_release_dataset(raw_events: list[dict[str, Any]], eia_comm_df: pd.DataFrame, eia_cush_df: pd.DataFrame | None) -> pd.DataFrame:
    """Align headline EIA Crude Oil Stocks Change with companion sub-indicators, API prior night, and EIA stock levels."""
    # Group companion EIA metrics by exact release timestamp
    by_ts: dict[str, dict[str, dict[str, Any]]] = {}
    api_releases: list[tuple[datetime, dict[str, Any]]] = []

    for ev in raw_events:
        title = str(ev.get("title") or "").strip()
        dt_str = str(ev.get("date") or "").strip()
        if not dt_str:
            continue
        dt_utc = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
        if title == "API Crude Oil Stock Change":
            api_releases.append((dt_utc, ev))
        else:
            by_ts.setdefault(dt_utc.isoformat(), {})[title] = ev

    api_releases.sort(key=lambda x: x[0])

    # Index official EIA weekly ending stocks by Friday week_ending date
    comm_df = eia_comm_df.copy()
    comm_df["diff_mbbl"] = comm_df["mbbl"].diff().round(3)
    comm_df["yoy_52w_diff_mbbl"] = (comm_df["mbbl"] - comm_df["mbbl"].shift(52)).round(3)
    comm_df["five_yr_min"] = comm_df["mbbl"].rolling(260, min_periods=104).min()
    comm_df["five_yr_max"] = comm_df["mbbl"].rolling(260, min_periods=104).max()
    comm_df["five_yr_pctile"] = (
        (comm_df["mbbl"] - comm_df["five_yr_min"])
        / (comm_df["five_yr_max"] - comm_df["five_yr_min"]).replace(0, np.nan)
        * 100.0
    ).round(1)
    comm_by_wk = comm_df.set_index("week_ending").to_dict(orient="index")

    cush_by_wk = {}
    if eia_cush_df is not None and not eia_cush_df.empty:
        cdf = eia_cush_df.copy()
        cdf["cush_diff_mbbl"] = cdf["mbbl"].diff().round(3)
        cush_by_wk = cdf.set_index("week_ending").to_dict(orient="index")

    rows = []
    for ts_iso in sorted(by_ts.keys()):
        grp = by_ts[ts_iso]
        headline = grp.get("EIA Crude Oil Stocks Change")
        if not headline:
            continue

        dt_utc = datetime.fromisoformat(ts_iso)
        dt_ny = dt_utc.astimezone(NY)
        if not (2023 <= dt_ny.year <= 2025):
            continue

        actual = _finite(headline.get("actual"))
        forecast = _finite(headline.get("forecast"))
        previous = _finite(headline.get("previous"))
        surprise = round(actual - forecast, 3) if (actual is not None and forecast is not None) else None

        cushing = grp.get("EIA Cushing Crude Oil Stocks Change") or {}
        gas = grp.get("EIA Gasoline Stocks Change") or {}
        dist = grp.get("EIA Distillate Stocks Change") or {}
        ref_u = grp.get("EIA Refinery Utilization Change") or {}
        imp = grp.get("EIA Crude Oil Imports Change") or {}
        exp = grp.get("EIA Crude Oil Exports Change") or {}
        runs = grp.get("EIA Refinery Crude Runs Change") or {}

        gas_act, gas_fc = _finite(gas.get("actual")), _finite(gas.get("forecast"))
        dist_act, dist_fc = _finite(dist.get("actual")), _finite(dist.get("forecast"))
        ref_act, ref_fc = _finite(ref_u.get("actual")), _finite(ref_u.get("forecast"))

        # Find most recent API release within 48 hours prior to EIA release
        prior_api = None
        for api_dt, api_ev in reversed(api_releases):
            delta_h = (dt_utc - api_dt).total_seconds() / 3600.0
            if 0 < delta_h <= 60:
                prior_api = (api_dt, api_ev)
                break

        api_act = _finite(prior_api[1].get("actual")) if prior_api else None
        api_fc = _finite(prior_api[1].get("forecast")) if prior_api else None

        # Match official EIA reference Friday (typically 5 days before Wednesday release, or 6 days before Thursday holiday release)
        rel_date = dt_ny.date()
        days_since_fri = (rel_date.weekday() - 4) % 7
        if days_since_fri == 0:
            days_since_fri = 7
        ref_friday = (rel_date - timedelta(days=days_since_fri)).isoformat()
        comm_info = comm_by_wk.get(ref_friday) or {}
        cush_info = cush_by_wk.get(ref_friday) or {}

        rows.append(
            {
                "release_date": rel_date.isoformat(),
                "release_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "release_ny": dt_ny.strftime("%Y-%m-%d %H:%M %Z"),
                "weekday_ny": dt_ny.strftime("%A"),
                "year": dt_ny.year,
                "ref_week_ending": ref_friday,
                "actual_mbbl": actual,
                "forecast_mbbl": forecast,
                "previous_mbbl": previous,
                "surprise_mbbl": surprise,
                "eia_official_level_mbbl": comm_info.get("mbbl"),
                "eia_official_change_mbbl": comm_info.get("diff_mbbl"),
                "eia_5yr_seasonal_pctile": comm_info.get("five_yr_pctile"),
                "eia_yoy_diff_mbbl": comm_info.get("yoy_52w_diff_mbbl"),
                "cushing_change_mbbl": _finite(cushing.get("actual")),
                "cushing_level_mbbl": cush_info.get("mbbl"),
                "gasoline_actual_mbbl": gas_act,
                "gasoline_forecast_mbbl": gas_fc,
                "gasoline_surprise_mbbl": round(gas_act - gas_fc, 3) if (gas_act is not None and gas_fc is not None) else None,
                "distillate_actual_mbbl": dist_act,
                "distillate_forecast_mbbl": dist_fc,
                "distillate_surprise_mbbl": round(dist_act - dist_fc, 3) if (dist_act is not None and dist_fc is not None) else None,
                "refinery_util_actual_pct": ref_act,
                "refinery_util_forecast_pct": ref_fc,
                "imports_change_mbbl": _finite(imp.get("actual")),
                "exports_change_mbbl": _finite(exp.get("actual")),
                "crude_runs_change_mbbl": _finite(runs.get("actual")),
                "api_prior_actual_mbbl": api_act,
                "api_prior_forecast_mbbl": api_fc,
            }
        )

    return pd.DataFrame(rows).sort_values("release_utc").reset_index(drop=True)


def fetch_yf_bars(symbol: str, start_iso: str, end_iso: str, interval: str = "1d") -> pd.DataFrame:
    ts1 = int(datetime.fromisoformat(f"{start_iso}T00:00:00+00:00").timestamp())
    ts2 = int(datetime.fromisoformat(f"{end_iso}T23:59:59+00:00").timestamp())
    resp = requests.get(
        YF_CHART_URL.format(symbol=symbol),
        params={"period1": ts1, "period2": ts2, "interval": interval, "includePrePost": "false"},
        headers=YF_HEADERS,
        timeout=25,
    )
    resp.raise_for_status()
    res = (resp.json().get("chart") or {}).get("result") or []
    if not res:
        raise ValueError(f"No Yahoo Finance data returned for {symbol} ({interval})")
    r0 = res[0]
    stamps = r0.get("timestamp") or []
    q = ((r0.get("indicators") or {}).get("quote") or [{}])[0]

    rows = []
    for i, ts in enumerate(stamps):
        o = (q.get("open") or [None])[i]
        h = (q.get("high") or [None])[i]
        l = (q.get("low") or [None])[i]
        c = (q.get("close") or [None])[i]
        v = (q.get("volume") or [0])[i]
        if None in (o, h, l, c):
            continue
        dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_ny = dt_utc.astimezone(NY)
        rows.append(
            {
                "ts_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date_ny": dt_ny.strftime("%Y-%m-%d"),
                "hour_ny": dt_ny.hour,
                "minute_ny": dt_ny.minute,
                "open": round(float(o), 4),
                "high": round(float(h), 4),
                "low": round(float(l), 4),
                "close": round(float(c), 4),
                "volume": int(v or 0),
            }
        )
    df = pd.DataFrame(rows)
    if interval == "1d":
        df = df.drop_duplicates(subset=["date_ny"], keep="last").sort_values("date_ny").reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=["ts_utc"], keep="last").sort_values("ts_utc").reset_index(drop=True)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Fetching TradingView US Energy Economic Calendar (2023-2025)...")
    raw_events = fetch_tv_energy_calendar(2023, 2025)
    print(f"   Fetched {len(raw_events)} raw energy release records.")

    print("2. Fetching Official EIA Weekly Commercial & Cushing Crude Stocks...")
    eia_comm = parse_eia_weekly_html("WCESTUS1")
    try:
        eia_cush = parse_eia_weekly_html("W_EPC0_SAX_YCUOK_MBBL")
    except Exception:
        eia_cush = None
    print(f"   EIA commercial weeks={len(eia_comm)}, Cushing weeks={len(eia_cush) if eia_cush is not None else 0}")

    eia_df = assemble_eia_release_dataset(raw_events, eia_comm, eia_cush)
    eia_csv = OUT_DIR / "eia_crude_inventories_2023_2025.csv"
    eia_df.to_csv(eia_csv, index=False)
    print(f"   Saved {len(eia_df)} EIA weekly releases -> {eia_csv}")

    print("3. Fetching Daily WTI (CL=F), Brent (BZ=F), DXY (DX-Y.NYB), USO (2022-12-01..2026-01-15)...")
    for sym, fname in [
        ("CL=F", "wti_daily_2023_2025.csv"),
        ("BZ=F", "brent_daily_2023_2025.csv"),
        ("DX-Y.NYB", "dxy_daily_2023_2025.csv"),
        ("USO", "uso_daily_2023_2025.csv"),
    ]:
        df_px = fetch_yf_bars(sym, "2022-12-01", "2026-01-15", interval="1d")
        df_px.to_csv(OUT_DIR / fname, index=False)
        print(f"   Saved {sym}: {len(df_px)} daily bars -> {fname}")

    print("4. Fetching Intraday 1h WTI (CL=F) for 2025 event-window study...")
    wti_1h = fetch_yf_bars("CL=F", "2024-12-15", "2026-01-05", interval="1h")
    wti_1h.to_csv(OUT_DIR / "wti_1h_2025.csv", index=False)
    print(f"   Saved CL=F 1h: {len(wti_1h)} hourly bars -> wti_1h_2025.csv")

    # Quick audit summary
    summary = {
        "total_eia_releases_2023_2025": int(len(eia_df)),
        "by_year": eia_df.groupby("year").size().to_dict(),
        "non_null_actual": int(eia_df["actual_mbbl"].notna().sum()),
        "non_null_forecast": int(eia_df["forecast_mbbl"].notna().sum()),
        "non_null_surprise": int(eia_df["surprise_mbbl"].notna().sum()),
        "non_null_cushing": int(eia_df["cushing_change_mbbl"].notna().sum()),
        "non_null_gasoline_surprise": int(eia_df["gasoline_surprise_mbbl"].notna().sum()),
        "non_null_api_prior": int(eia_df["api_prior_actual_mbbl"].notna().sum()),
        "first_release": str(eia_df["release_date"].iloc[0]),
        "last_release": str(eia_df["release_date"].iloc[-1]),
        "exact_match_with_eia_gov_pct": round(
            float((np.abs(eia_df["actual_mbbl"] - eia_df["eia_official_change_mbbl"]) <= 0.05).mean() * 100.0), 1
        ),
    }
    print("SUMMARY:", json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
