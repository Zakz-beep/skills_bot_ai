"""Comprehensive Quantitative Research on US Natural Gas (Henry Hub NG=F) — 2023 to 2026.

Analyzes 5 core dimensions and compares directly against WTI (CL=F):
1. EIA Weekly Natural Gas Storage (Thursday 10:30 NY) — Official levels, 5-year seasonal surplus/deficit,
   weather-implied causal surprise, and exact 1h/5m release-window price, volatility & volume shocks.
2. Weather Demand Engine (Open-Meteo 2023-2026 Chicago/NY/Houston HDD & CDD) — How cold/heat shocks
   drive NG=F returns, storage draws, and seasonal risk ("Widowmaker" shoulder vs winter regime).
3. Futures Roll & Contango Drag (`NG=F` vs `UNG` ETF) — Real structural roll/decay comparison.
4. Intraday ORB & Kalman Filter on `NG=F` (2y 1h + 60d 5m) — Does NG=F break out or mean-revert like WTI?
5. Specialized 4-State Gaussian HMM on `NG=F` — Volatility regimes vs WTI.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research" / "eia_wti"))

import oil_hmm_cli as oh
import param_lab_cli as pl

NY = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHART_DIR = BASE_DIR / "charts"

YF_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}
TV_CALENDAR_URL = "https://economic-calendar.tradingview.com/events"
TV_HEADERS = {
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) skills-bot-ai/1.0",
}
EIA_NG_URL = "https://www.eia.gov/dnav/ng/hist/nw2_epg0_swo_r48_bcfw.htm"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def fetch_yf(symbol: str, *, interval: str, range_str: str | None = None, start_iso: str | None = None, end_iso: str | None = None) -> pd.DataFrame:
    params: dict[str, Any] = {"interval": interval, "includePrePost": "false"}
    if start_iso and end_iso:
        params["period1"] = int(datetime.fromisoformat(f"{start_iso}T00:00:00+00:00").timestamp())
        params["period2"] = int(datetime.fromisoformat(f"{end_iso}T23:59:59+00:00").timestamp())
    else:
        params["range"] = range_str
    resp = requests.get(YF_CHART_URL.format(symbol=symbol), params=params, headers=YF_HEADERS, timeout=25)
    resp.raise_for_status()
    r0 = (resp.json().get("chart") or {}).get("result")[0]
    stamps = r0.get("timestamp") or []
    q = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
    rows = []
    for i, ts in enumerate(stamps):
        o, h, l, c, v = q["open"][i], q["high"][i], q["low"][i], q["close"][i], q["volume"][i]
        if None in (o, h, l, c) or float(c) <= 0:
            continue
        dt_u = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_n = dt_u.astimezone(NY)
        rows.append(
            {
                "ts_utc": dt_u.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date_ny": dt_n.strftime("%Y-%m-%d"),
                "hour_ny": dt_n.hour,
                "minute_ny": dt_n.minute,
                "time_ny": dt_n.strftime("%H:%M"),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": int(v or 0),
            }
        )
    df = pd.DataFrame(rows)
    if interval == "1d":
        return df.drop_duplicates(subset=["date_ny"], keep="last").sort_values("date_ny").reset_index(drop=True)
    return df.drop_duplicates(subset=["ts_utc"], keep="last").sort_values("ts_utc").reset_index(drop=True)


def fetch_eia_ng_storage_html() -> pd.DataFrame:
    """Parse official eia.gov Lower-48 Weekly Working Gas in Underground Storage (Bcf)."""
    resp = requests.get(EIA_NG_URL, headers=YF_HEADERS, timeout=20)
    resp.raise_for_status()
    html = resp.text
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
        yr = int(m.group(1))
        for cm in cell_pattern.finditer(m.group(2)):
            raw_md = re.sub(r"&nbsp;|\s+", "", cm.group(1))
            raw_val = re.sub(r"&nbsp;|,|\s+", "", cm.group(2))
            if not raw_md or not raw_val or "/" not in raw_md:
                continue
            try:
                mo_s, dy_s = raw_md.split("/")
                wk_d = date(yr, int(mo_s), int(dy_s))
                records.append({"week_ending": wk_d.isoformat(), "storage_bcf": float(raw_val)})
            except ValueError:
                continue
    df = pd.DataFrame(records).drop_duplicates(subset=["week_ending"]).sort_values("week_ending").reset_index(drop=True)
    df["flow_bcf"] = df["storage_bcf"].diff()
    df["woy"] = pd.to_datetime(df["week_ending"]).dt.isocalendar().week.astype(int)
    # Causal 5-year rolling seasonal average (same ISO week over prior 5 years only!)
    lvl_5y, flow_5y = [], []
    for i, r in df.iterrows():
        wk = r["woy"]
        yr_cur = int(r["week_ending"][:4])
        prior = df.iloc[:i]
        same_wk = prior[(prior["woy"] == wk) & (prior["week_ending"].str.slice(0, 4).astype(int) >= yr_cur - 5)]
        lvl_5y.append(float(same_wk["storage_bcf"].mean()) if len(same_wk) >= 3 else np.nan)
        flow_5y.append(float(same_wk["flow_bcf"].mean()) if len(same_wk) >= 3 else np.nan)
    df["storage_5y_avg_bcf"] = lvl_5y
    df["flow_5y_avg_bcf"] = flow_5y
    df["surplus_vs_5y_bcf"] = df["storage_bcf"] - df["storage_5y_avg_bcf"]
    df["surplus_vs_5y_pct"] = (df["surplus_vs_5y_bcf"] / df["storage_5y_avg_bcf"]) * 100.0
    df["seasonal_flow_surprise_bcf"] = df["flow_bcf"] - df["flow_5y_avg_bcf"]
    return df


def fetch_tv_natgas_calendar(start_year: int = 2023, end_year: int = 2026) -> pd.DataFrame:
    """Fetch exact Thursday 10:30 NY EIA Natural Gas Stocks Change timestamps & actuals."""
    session = requests.Session()
    session.headers.update(TV_HEADERS)
    rows = []
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            d0 = date(yr, mo, 1)
            if d0 > date(2026, 12, 5):
                break
            d1 = date(2026, 12, 5) if (yr == 2026 and mo == 12) else ((date(yr, mo + 1, 1) - timedelta(days=1)) if mo < 12 else date(yr, 12, 31))
            resp = session.get(
                TV_CALENDAR_URL,
                params={"from": f"{d0.isoformat()}T00:00:00.000Z", "to": f"{d1.isoformat()}T23:59:59.000Z", "countries": "US"},
                timeout=20,
            )
            resp.raise_for_status()
            for item in resp.json().get("result") or []:
                if str(item.get("title") or "").strip() != "EIA Natural Gas Stocks Change":
                    continue
                if item.get("actual") is None:
                    continue
                dt_u = datetime.fromisoformat(str(item["date"]).replace("Z", "+00:00")).astimezone(timezone.utc)
                dt_n = dt_u.astimezone(NY)
                rows.append(
                    {
                        "release_utc": dt_u.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "release_date": dt_n.strftime("%Y-%m-%d"),
                        "weekday_ny": dt_n.strftime("%A"),
                        "year": dt_n.year,
                        "actual_bcf": float(item["actual"]),
                        "previous_bcf": float(item["previous"]) if item.get("previous") is not None else np.nan,
                    }
                )
            time.sleep(0.08)
    return pd.DataFrame(rows).drop_duplicates(subset=["release_utc"]).sort_values("release_utc").reset_index(drop=True)


def fetch_us_gas_weather_hdd_cdd() -> pd.DataFrame:
    """Fetch 2023-2026 daily mean temperatures for Chicago (Midwest), New York (Northeast), Houston (Gulf) -> Population-weighted HDD/CDD."""
    resp = requests.get(
        OPEN_METEO_ARCHIVE,
        params={
            "latitude": "41.88,40.71,29.76",
            "longitude": "-87.63,-74.01,-95.37",
            "start_date": "2022-12-01",
            "end_date": "2026-12-03",
            "daily": "temperature_2m_mean",
            "timezone": "America/New_York",
        },
        timeout=25,
    )
    resp.raise_for_status()
    arr = resp.json()
    # Weighting: 40% Midwest (Chicago), 40% Northeast (NY), 20% South/Gulf (Houston)
    weights = [0.40, 0.40, 0.20]
    dates = arr[0]["daily"]["time"]
    temps = np.zeros(len(dates), dtype=float)
    for w, item in zip(weights, arr):
        t = np.asarray([float(x) if x is not None else np.nan for x in item["daily"]["temperature_2m_mean"]])
        temps += w * t
    # 65°F = 18.333°C base for HDD and CDD
    hdd = np.maximum(18.333 - temps, 0.0)
    cdd = np.maximum(temps - 18.333, 0.0)
    df = pd.DataFrame({"date_ny": dates, "us_weighted_temp_c": np.round(temps, 2), "hdd_c": np.round(hdd, 2), "cdd_c": np.round(cdd, 2)})
    # Rolling 7-day cumulative HDD & CDD (matches EIA weekly storage week!)
    df["hdd_7d"] = df["hdd_c"].rolling(7).sum()
    df["cdd_7d"] = df["cdd_c"].rolling(7).sum()
    df["hdd_chg_7d"] = df["hdd_7d"] - df["hdd_7d"].shift(7)
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Fetching NG=F (1d 4y, 1h 2y, 5m 60d), UNG (1d 4y), CL=F (1d 4y)...")
    ng_1d = fetch_yf("NG=F", interval="1d", start_iso="2022-12-01", end_iso="2026-12-05")
    ng_1h = fetch_yf("NG=F", interval="1h", range_str="2y")
    ng_5m = fetch_yf("NG=F", interval="5m", range_str="60d")
    ung_1d = fetch_yf("UNG", interval="1d", start_iso="2022-12-01", end_iso="2026-12-05")
    wti_1d = fetch_yf("CL=F", interval="1d", start_iso="2022-12-01", end_iso="2026-12-05")

    ng_1d.to_csv(DATA_DIR / "ng_daily_2023_2026.csv", index=False)
    ng_1h.to_csv(DATA_DIR / "ng_1h_2025_2026.csv", index=False)
    ng_5m.to_csv(DATA_DIR / "ng_5m_60d.csv", index=False)
    ung_1d.to_csv(DATA_DIR / "ung_daily_2023_2026.csv", index=False)

    print("2. Fetching Official EIA Natural Gas Storage + TV Calendar + Open-Meteo HDD/CDD...")
    eia_hist = fetch_eia_ng_storage_html()
    tv_cal = fetch_tv_natgas_calendar(2023, 2026)
    wx = fetch_us_gas_weather_hdd_cdd()

    eia_hist.to_csv(DATA_DIR / "eia_ng_official_storage.csv", index=False)
    wx.to_csv(DATA_DIR / "us_gas_weather_hdd_cdd.csv", index=False)

    # Align TV Thursday release with official EIA prior Friday week_ending + weather over that storage week!
    eia_by_wk = eia_hist.set_index("week_ending").to_dict(orient="index")
    wx_by_d = wx.set_index("date_ny").to_dict(orient="index")

    merged_rows = []
    for _, r in tv_cal.iterrows():
        rel_d = date.fromisoformat(r["release_date"])
        days_fri = (rel_d.weekday() - 4) % 7 or 7
        ref_fri = (rel_d - timedelta(days=days_fri)).isoformat()
        info = eia_by_wk.get(ref_fri) or {}
        wx_fri = wx_by_d.get(ref_fri) or {}
        wx_rel = wx_by_d.get((rel_d - timedelta(days=1)).isoformat()) or {}
        merged_rows.append(
            {
                **r.to_dict(),
                "ref_week_ending": ref_fri,
                "storage_bcf": info.get("storage_bcf"),
                "storage_5y_avg_bcf": info.get("storage_5y_avg_bcf"),
                "surplus_vs_5y_bcf": info.get("surplus_vs_5y_bcf"),
                "surplus_vs_5y_pct": info.get("surplus_vs_5y_pct"),
                "flow_5y_avg_bcf": info.get("flow_5y_avg_bcf"),
                "seasonal_flow_surprise_bcf": info.get("seasonal_flow_surprise_bcf"),
                "hdd_7d_ref_week": wx_fri.get("hdd_7d"),
                "cdd_7d_ref_week": wx_fri.get("cdd_7d"),
                "hdd_chg_to_release": (wx_rel.get("hdd_7d") - wx_fri.get("hdd_7d")) if (wx_rel.get("hdd_7d") is not None and wx_fri.get("hdd_7d") is not None) else np.nan,
            }
        )
    rel_df = pd.DataFrame(merged_rows).sort_values("release_utc").reset_index(drop=True)

    # Walk-Forward Weather-Implied Storage Model: E[flow_bcf | flow_5y_avg, hdd_7d, cdd_7d, prev_flow]
    # Strictly causal starting from index 35!
    wf_exp = np.full(len(rel_df), np.nan)
    for i in range(35, len(rel_df)):
        hist = rel_df.iloc[:i].dropna(subset=["actual_bcf", "flow_5y_avg_bcf", "hdd_7d_ref_week", "cdd_7d_ref_week"])
        row = rel_df.iloc[i]
        if len(hist) >= 25 and pd.notna(row["flow_5y_avg_bcf"]) and pd.notna(row["hdd_7d_ref_week"]):
            Xh = np.column_stack([
                np.ones(len(hist)),
                hist["flow_5y_avg_bcf"].to_numpy(float),
                hist["hdd_7d_ref_week"].to_numpy(float),
                hist["cdd_7d_ref_week"].to_numpy(float),
            ])
            yh = hist["actual_bcf"].to_numpy(float)
            beta = np.linalg.pinv(Xh.T @ Xh) @ (Xh.T @ yh)
            wf_exp[i] = float(beta[0] + beta[1] * row["flow_5y_avg_bcf"] + beta[2] * row["hdd_7d_ref_week"] + beta[3] * row["cdd_7d_ref_week"])
    rel_df["wf_weather_expected_bcf"] = wf_exp
    rel_df["wf_weather_surprise_bcf"] = rel_df["actual_bcf"] - rel_df["wf_weather_expected_bcf"]

    # Attach NG=F daily + 1h + 5m returns
    ng_1d["prev_close"] = ng_1d["close"].shift(1)
    ng_1d["ret_cc_pct"] = ((ng_1d["close"] / ng_1d["prev_close"]) - 1.0) * 100.0
    ng_1d["ret_oc_pct"] = ((ng_1d["close"] / ng_1d["open"]) - 1.0) * 100.0
    ng_1d["range_pct"] = ((ng_1d["high"] - ng_1d["low"]) / ng_1d["open"]) * 100.0
    ng_1d["fwd_3d_pct"] = ((ng_1d["close"].shift(-3) / ng_1d["close"]) - 1.0) * 100.0
    rel_df = rel_df.merge(
        ng_1d[["date_ny", "open", "high", "low", "close", "volume", "ret_cc_pct", "ret_oc_pct", "range_pct", "fwd_3d_pct"]],
        left_on="release_date",
        right_on="date_ny",
        how="left",
    )

    ng_1h["dt_utc"] = pd.to_datetime(ng_1h["ts_utc"], utc=True)
    h_idx = ng_1h.set_index("dt_utc")
    r_1h, r_4h, r_post = [], [], []
    for _, r in rel_df.iterrows():
        t0 = pd.Timestamp(r["release_utc"]).floor("h")
        t4 = t0 + pd.Timedelta(hours=4)
        if t0 in h_idx.index:
            p0 = float(h_idx.loc[t0]["open"])
            p1 = float(h_idx.loc[t0]["close"])
            r_1h.append((p1 / p0 - 1.0) * 100.0)
            if t4 in h_idx.index:
                p4 = float(h_idx.loc[t4]["close"])
                r_4h.append((p4 / p0 - 1.0) * 100.0)
                r_post.append((p4 / p1 - 1.0) * 100.0)
            else:
                r_4h.append(np.nan)
                r_post.append(np.nan)
        else:
            r_1h.append(np.nan)
            r_4h.append(np.nan)
            r_post.append(np.nan)
    rel_df["ng_1h_release_pct"] = r_1h
    rel_df["ng_4h_release_pct"] = r_4h
    rel_df["ng_post1h_to_4h_pct"] = r_post
    rel_df.to_csv(DATA_DIR / "natgas_eia_event_study_2023_2026.csv", index=False)

    # -------------------------------------------------------------------
    # Compute Research Analytics
    # -------------------------------------------------------------------
    out: dict[str, Any] = {}

    # A. NG=F vs WTI (CL=F) Structural Risk & UNG Contango Roll Drag (2023-2026)
    ng_23 = ng_1d[ng_1d["date_ny"] >= "2023-01-01"].copy()
    wti_23 = wti_1d[wti_1d["date_ny"] >= "2023-01-01"].copy()
    ung_23 = ung_1d[ung_1d["date_ny"] >= "2023-01-01"].copy()

    ng_r = np.log(ng_23["close"] / ng_23["close"].shift(1)).dropna()
    wti_r = np.log(wti_23["close"] / wti_23["close"].shift(1)).dropna()
    ung_r = np.log(ung_23["close"] / ung_23["close"].shift(1)).dropna()

    def _risk_profile(px: pd.Series, r: pd.Series) -> dict[str, Any]:
        eq = px / px.iloc[0]
        dd = float(np.min((eq / eq.cummax() - 1.0) * 100.0))
        return {
            "start_px": round(float(px.iloc[0]), 2),
            "end_px": round(float(px.iloc[-1]), 2),
            "total_return_pct": round(float((px.iloc[-1] / px.iloc[0] - 1.0) * 100.0), 1),
            "ann_vol_pct": round(float(r.std(ddof=1) * math.sqrt(252) * 100.0), 1),
            "max_dd_pct": round(dd, 1),
            "daily_p99_abs_move_pct": round(float(np.percentile(np.abs(r) * 100.0, 99)), 2),
            "skewness": round(float(stats.skew(r)), 2),
            "kurtosis": round(float(stats.kurtosis(r)), 2),
        }

    # Month-by-month seasonality of NG=F returns & volatility
    ng_23["month"] = pd.to_datetime(ng_23["date_ny"]).dt.month
    ng_23["abs_ret"] = ng_23["ret_cc_pct"].abs()
    seasonality = []
    for mo, g in ng_23.groupby("month"):
        seasonality.append(
            {
                "month": int(mo),
                "mean_daily_ret_pct": round(float(g["ret_cc_pct"].mean()), 3),
                "ann_vol_pct": round(float(g["ret_cc_pct"].std(ddof=1) * math.sqrt(252)), 1),
                "mean_range_pct": round(float(g["range_pct"].mean()), 2),
                "pos_days_pct": round(float((g["ret_cc_pct"] > 0).mean() * 100.0), 1),
            }
        )

    out["natgas_vs_wti_profile_2023_2026"] = {
        "NG_F": _risk_profile(ng_23["close"], ng_r),
        "UNG_etf_roll_drag": _risk_profile(ung_23["close"], ung_r),
        "WTI_CL_F": _risk_profile(wti_23["close"], wti_r),
        "monthly_seasonality": seasonality,
    }

    # B. Thursday EIA Natural Gas Storage Impact (Microstructure + Surprise Reaction)
    ng_dates = set(rel_df["release_date"])
    ng_23["is_eia_thu"] = ng_23["date_ny"].isin(ng_dates)
    e_y = ng_23[ng_23["is_eia_thu"]]
    e_n = ng_23[~ng_23["is_eia_thu"]]

    # 10am NY hour volume & range spike (2025-2026 1h)
    h10 = ng_1h[ng_1h["hour_ny"] == 10].copy()
    h10["rng_pct"] = (h10["high"] - h10["low"]) / h10["open"] * 100.0
    h10["is_eia"] = h10["date_ny"].isin(ng_dates)
    h10_y, h10_n = h10[h10["is_eia"]], h10[~h10["is_eia"]]

    def _pair(col_x: str, col_y: str) -> dict[str, Any]:
        sub = rel_df[[col_x, col_y]].dropna()
        if len(sub) < 8:
            return {"n": int(len(sub))}
        x, y = sub[col_x].to_numpy(float), sub[col_y].to_numpy(float)
        rp, pp = stats.pearsonr(x, y)
        rs, ps = stats.spearmanr(x, y)
        nz = (x != 0) & (y != 0)
        inv_hit = float(np.mean(np.sign(x[nz]) == -np.sign(y[nz])) * 100.0)
        return {
            "n": int(len(sub)),
            "pearson_r": round(float(rp), 3),
            "pearson_p": round(float(pp), 4),
            "spearman_rho": round(float(rs), 3),
            "spearman_p": round(float(ps), 4),
            "inv_hit_pct": round(inv_hit, 1),
        }

    out["eia_thursday_storage_impact"] = {
        "releases_2023_2026": int(len(rel_df)),
        "daily_range_eia_vs_other": {
            "eia_pct": round(float(e_y["range_pct"].mean()), 2),
            "non_eia_pct": round(float(e_n["range_pct"].mean()), 2),
            "p_val": round(float(stats.ttest_ind(e_y["range_pct"].dropna(), e_n["range_pct"].dropna(), equal_var=False).pvalue), 4),
        },
        "10am_ny_hour_2025_2026": {
            "eia_n": int(len(h10_y)),
            "non_eia_n": int(len(h10_n)),
            "range_eia_pct": round(float(h10_y["rng_pct"].mean()), 2),
            "range_non_eia_pct": round(float(h10_n["rng_pct"].mean()), 2),
            "range_lift_pct": round(float((h10_y["rng_pct"].mean() / h10_n["rng_pct"].mean() - 1.0) * 100.0), 1),
            "range_p_val": round(float(stats.ttest_ind(h10_y["rng_pct"], h10_n["rng_pct"], equal_var=False).pvalue), 6),
            "vol_eia": int(h10_y["volume"].mean()),
            "vol_non_eia": int(h10_n["volume"].mean()),
            "vol_lift_pct": round(float((h10_y["volume"].mean() / h10_n["volume"].mean() - 1.0) * 100.0), 1),
            "vol_p_val": round(float(stats.ttest_ind(h10_y["volume"], h10_n["volume"], equal_var=False).pvalue), 6),
        },
        "seasonal_surprise_vs_ng_1h_2025_2026": _pair("seasonal_flow_surprise_bcf", "ng_1h_release_pct"),
        "wf_weather_surprise_vs_ng_1h_2025_2026": _pair("wf_weather_surprise_bcf", "ng_1h_release_pct"),
        "wf_weather_surprise_vs_ng_oc_2023_2026": _pair("wf_weather_surprise_bcf", "ret_oc_pct"),
        "surplus_vs_5y_vs_ng_price_level": _pair("surplus_vs_5y_pct", "close"),
        "post_1h_vs_next_3h_drift_2025_2026": _pair("ng_1h_release_pct", "ng_post1h_to_4h_pct"),
    }

    # C. Weather HDD/CDD Shock vs NG=F Weekly Returns
    ng_wx = ng_23.merge(wx, on="date_ny", how="inner")
    ng_wx["ng_5d_ret"] = (ng_wx["close"] / ng_wx["close"].shift(5) - 1.0) * 100.0
    ng_wx["hdd_5d_chg"] = ng_wx["hdd_7d"] - ng_wx["hdd_7d"].shift(5)
    winter_wx = ng_wx[ng_wx["month"].isin([11, 12, 1, 2, 3])].dropna(subset=["ng_5d_ret", "hdd_5d_chg"])
    rw_p, pw_p = stats.pearsonr(winter_wx["hdd_5d_chg"], winter_wx["ng_5d_ret"])
    rw_s, pw_s = stats.spearmanr(winter_wx["hdd_5d_chg"], winter_wx["ng_5d_ret"])
    out["weather_hdd_impact_winter"] = {
        "winter_days_n": int(len(winter_wx)),
        "hdd_5d_chg_vs_ng_5d_ret_pearson_r": round(float(rw_p), 3),
        "pearson_p": round(float(pw_p), 4),
        "spearman_rho": round(float(rw_s), 3),
        "spearman_p": round(float(pw_s), 4),
    }

    # D. Intraday ORB & Kalman on NG=F (using same causal framework as WTI!)
    import research_kalman_orb_wti as rk
    ng_1h_sorted = ng_1h.sort_values("ts_utc").reset_index(drop=True)
    kf_ng = pl._kalman_series(ng_1h_sorted["close"].to_numpy(float), q_level=0.05, q_slope=0.005, r_obs=1.0)
    out["natgas_intraday_orb_kalman_2025_2026"] = {
        "ny_0900_breakout_no_stop": rk.backtest_1h_orb(ng_1h_sorted, orb_hour_ny=9, exit_hour_ny=14, mode="breakout"),
        "ny_0900_fade_no_stop": rk.backtest_1h_orb(ng_1h_sorted, orb_hour_ny=9, exit_hour_ny=14, mode="fade"),
        "ny_0900_kalman_aligned_breakout": rk.backtest_1h_orb(ng_1h_sorted, orb_hour_ny=9, exit_hour_ny=14, mode="breakout", kalman_series=kf_ng, kalman_filter="aligned"),
        "ny_0900_kalman_divergent_fade": rk.backtest_1h_orb(ng_1h_sorted, orb_hour_ny=9, exit_hour_ny=14, mode="fade", kalman_series=kf_ng, kalman_filter="divergent"),
        "london_0300_to_0900_breakout": rk.backtest_1h_orb(ng_1h_sorted, orb_hour_ny=3, exit_hour_ny=9, mode="breakout"),
        "5m_ny_0900_15m_breakout_60d": rk.backtest_5m_orb(ng_5m, start_hhmm="09:00", orb_minutes=15, exit_hhmm="14:30", mode="breakout"),
        "5m_ny_0900_15m_fade_60d": rk.backtest_5m_orb(ng_5m, start_hhmm="09:00", orb_minutes=15, exit_hhmm="14:30", mode="fade"),
    }

    # E. 3-State & 4-State Gaussian HMM on NG=F (Daily 2023-2026)
    ng_feat = ng_23.copy()
    ng_feat["ret"] = np.log(ng_feat["close"] / ng_feat["close"].shift(1)) * 100.0
    ng_feat["mom5"] = np.log(ng_feat["close"] / ng_feat["close"].shift(5)) * 100.0
    hl_c = 1.0 / math.sqrt(4.0 * math.log(2.0))
    ng_feat["park_vol"] = np.abs(np.log(np.maximum(ng_feat["high"] / ng_feat["low"], 1.0))) * hl_c * 100.0
    ng_feat = ng_feat.dropna(subset=["ret", "mom5", "park_vol"]).reset_index(drop=True)
    X_ng = ng_feat[["ret", "mom5", "park_vol"]].to_numpy(float)
    hmm_ng = oh.GaussianHMM(n_states=4, cov_type="diag", stickiness=6.0).fit(X_ng)
    sc_ng = hmm_ng.score_and_filter(X_ng)
    st_ng = sc_ng["causal_state"]
    ng_profiles = []
    for k in range(4):
        m = st_ng == k
        sub = ng_feat.loc[m]
        ng_profiles.append(
            {
                "state": k,
                "bars": int(np.sum(m)),
                "share_pct": round(float(np.sum(m) / len(ng_feat) * 100.0), 1),
                "mean_daily_ret_pct": round(float(sub["ret"].mean()), 3),
                "ann_vol_pct": round(float(sub["ret"].std(ddof=1) * math.sqrt(252)), 1) if len(sub) > 1 else 0.0,
            }
        )
    out["natgas_4state_hmm_2023_2026"] = {
        "asof": str(ng_feat.iloc[-1]["date_ny"]),
        "current_price": round(float(ng_feat.iloc[-1]["close"]), 3),
        "current_state": int(st_ng[-1]),
        "current_probs": [round(float(v), 3) for v in sc_ng["filtered_probs"][-1]],
        "regime_profiles": ng_profiles,
    }

    (DATA_DIR / "natgas_research_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
