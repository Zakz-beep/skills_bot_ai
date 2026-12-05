"""Phase 2 Deep-Dive: Tradability, Microstructure Timing (5m & 1h), Walk-Forward Residual, and Out-of-Sample 2026 Test.

Answers three practical trading questions without look-ahead bias:
1. API Window (Tuesday 16:30 NY): How much happens BEFORE 16:30 NY vs 16:30-17:00 NY vs AFTER 17:00/18:00 NY -> Wed 10:00 NY?
   Can a trader actually profit entering AFTER the API print comes out?
2. Unpriced EIA Shock (Wednesday 10:30 NY): Using walk-forward E[EIA | Forecast, API], when EIA contradicts API
   (or shocks beyond API), does WTI move predictably, and how fast (first 5 mins vs next 30m-4h)?
3. WTI-Brent Spread (CL=F - BZ=F): Does the 58% hit-rate survive out-of-sample in 2026 and cover realistic transaction costs?
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy import stats

import fetch_data as fd

NY = ZoneInfo("America/New_York")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def fetch_2026_calendar_and_prices() -> None:
    """Extend calendar to 2023-2026 (through Dec 4, 2026) and pull 2y 1h CL=F/BZ=F + 60d 5m CL=F."""
    print("1. Fetching 2026 US Energy Calendar monthly chunks (Out-of-Sample)...")
    session = requests.Session()
    session.headers.update(fd.TV_HEADERS)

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

    windows = []
    for mo in range(1, 13):
        d_start = date(2026, mo, 1)
        d_end = date(2026, 12, 5) if mo == 12 else (date(2026, mo + 1, 1) - timedelta(days=1))
        if d_start > date(2026, 12, 5):
            break
        windows.append((f"{d_start.isoformat()}T00:00:00.000Z", f"{d_end.isoformat()}T23:59:59.000Z"))

    by_id: dict[str, dict[str, Any]] = {}
    for w_from, w_to in windows:
        resp = session.get(fd.TV_CALENDAR_URL, params={"from": w_from, "to": w_to, "countries": "US"}, timeout=20)
        resp.raise_for_status()
        for item in resp.json().get("result") or []:
            title = str(item.get("title") or "").strip()
            if title in target_titles and item.get("actual") is not None:
                eid = str(item.get("id") or f"{title}_{item.get('date')}")
                by_id[eid] = item
        time.sleep(0.1)

    eia_comm = fd.parse_eia_weekly_html("WCESTUS1")
    try:
        eia_cush = fd.parse_eia_weekly_html("W_EPC0_SAX_YCUOK_MBBL")
    except Exception:
        eia_cush = None

    # Reuse assemble logic for 2026 by temporarily adapting year check
    raw_2026 = list(by_id.values())
    by_ts: dict[str, dict[str, dict[str, Any]]] = {}
    api_releases: list[tuple[datetime, dict[str, Any]]] = []
    for ev in raw_2026:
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

    comm_df = eia_comm.copy()
    comm_df["diff_mbbl"] = comm_df["mbbl"].diff().round(3)
    comm_by_wk = comm_df.set_index("week_ending").to_dict(orient="index")
    cush_by_wk = eia_cush.set_index("week_ending").to_dict(orient="index") if eia_cush is not None else {}

    rows_26 = []
    for ts_iso in sorted(by_ts.keys()):
        grp = by_ts[ts_iso]
        headline = grp.get("EIA Crude Oil Stocks Change")
        if not headline or headline.get("actual") is None:
            continue
        dt_utc = datetime.fromisoformat(ts_iso)
        dt_ny = dt_utc.astimezone(NY)
        if dt_ny.year != 2026:
            continue
        actual = fd._finite(headline.get("actual"))
        forecast = fd._finite(headline.get("forecast"))
        previous = fd._finite(headline.get("previous"))
        surprise = round(actual - forecast, 3) if (actual is not None and forecast is not None) else None

        cushing = grp.get("EIA Cushing Crude Oil Stocks Change") or {}
        gas = grp.get("EIA Gasoline Stocks Change") or {}
        dist = grp.get("EIA Distillate Stocks Change") or {}
        gas_act, gas_fc = fd._finite(gas.get("actual")), fd._finite(gas.get("forecast"))
        dist_act, dist_fc = fd._finite(dist.get("actual")), fd._finite(dist.get("forecast"))

        prior_api = None
        for api_dt, api_ev in reversed(api_releases):
            delta_h = (dt_utc - api_dt).total_seconds() / 3600.0
            if 0 < delta_h <= 60:
                prior_api = (api_dt, api_ev)
                break
        api_act = fd._finite(prior_api[1].get("actual")) if prior_api else None
        api_fc = fd._finite(prior_api[1].get("forecast")) if prior_api else None
        api_utc_str = prior_api[0].strftime("%Y-%m-%dT%H:%M:%SZ") if prior_api else None

        rel_date = dt_ny.date()
        days_since_fri = (rel_date.weekday() - 4) % 7 or 7
        ref_friday = (rel_date - timedelta(days=days_since_fri)).isoformat()

        rows_26.append(
            {
                "release_date": rel_date.isoformat(),
                "release_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "release_ny": dt_ny.strftime("%Y-%m-%d %H:%M %Z"),
                "weekday_ny": dt_ny.strftime("%A"),
                "year": 2026,
                "ref_week_ending": ref_friday,
                "actual_mbbl": actual,
                "forecast_mbbl": forecast,
                "previous_mbbl": previous,
                "surprise_mbbl": surprise,
                "eia_official_level_mbbl": (comm_by_wk.get(ref_friday) or {}).get("mbbl"),
                "eia_official_change_mbbl": (comm_by_wk.get(ref_friday) or {}).get("diff_mbbl"),
                "cushing_change_mbbl": fd._finite(cushing.get("actual")),
                "cushing_level_mbbl": (cush_by_wk.get(ref_friday) or {}).get("mbbl"),
                "gasoline_actual_mbbl": gas_act,
                "gasoline_forecast_mbbl": gas_fc,
                "gasoline_surprise_mbbl": round(gas_act - gas_fc, 3) if (gas_act is not None and gas_fc is not None) else None,
                "distillate_actual_mbbl": dist_act,
                "distillate_forecast_mbbl": dist_fc,
                "distillate_surprise_mbbl": round(dist_act - dist_fc, 3) if (dist_act is not None and dist_fc is not None) else None,
                "api_prior_actual_mbbl": api_act,
                "api_prior_forecast_mbbl": api_fc,
                "api_release_utc": api_utc_str,
            }
        )

    df26 = pd.DataFrame(rows_26).sort_values("release_utc").reset_index(drop=True)
    df26.to_csv(DATA_DIR / "eia_crude_inventories_2026_oos.csv", index=False)
    print(f"   Saved 2026 OOS releases: {len(df26)}")

    # Also fetch exact API timestamps for 2025 so we have exact API release_utc across Dec 2024 - Dec 2026!
    print("2. Fetching full 2-year daily + 1h CL=F & BZ=F (2024-12-10..2026-12-05) + 60d 5m CL=F...")
    wti_1d_all = fd.fetch_yf_bars("CL=F", "2022-12-01", "2026-12-05", interval="1d")
    brent_1d_all = fd.fetch_yf_bars("BZ=F", "2022-12-01", "2026-12-05", interval="1d")
    wti_1d_all.to_csv(DATA_DIR / "wti_daily_2023_2026.csv", index=False)
    brent_1d_all.to_csv(DATA_DIR / "brent_daily_2023_2026.csv", index=False)

    wti_1h_2y = fd.fetch_yf_bars("CL=F", "2024-12-10", "2026-12-05", interval="1h")
    brent_1h_2y = fd.fetch_yf_bars("BZ=F", "2024-12-10", "2026-12-05", interval="1h")
    wti_1h_2y.to_csv(DATA_DIR / "wti_1h_2025_2026.csv", index=False)
    brent_1h_2y.to_csv(DATA_DIR / "brent_1h_2025_2026.csv", index=False)
    print(f"   Saved 1h bars: CL=F={len(wti_1h_2y)}, BZ=F={len(brent_1h_2y)}")

    # 5m bars via range=60d
    resp5 = requests.get(
        fd.YF_CHART_URL.format(symbol="CL=F"),
        params={"range": "60d", "interval": "5m", "includePrePost": "false"},
        headers=fd.YF_HEADERS,
        timeout=25,
    )
    resp5.raise_for_status()
    r0 = resp5.json()["chart"]["result"][0]
    st5 = r0["timestamp"]
    q5 = r0["indicators"]["quote"][0]
    rows5 = []
    for i, ts in enumerate(st5):
        o, h, l, c, v = q5["open"][i], q5["high"][i], q5["low"][i], q5["close"][i], q5["volume"][i]
        if None in (o, h, l, c):
            continue
        dt_u = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_n = dt_u.astimezone(NY)
        rows5.append(
            {
                "ts_utc": dt_u.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date_ny": dt_n.strftime("%Y-%m-%d"),
                "time_ny": dt_n.strftime("%H:%M"),
                "open": round(float(o), 4),
                "high": round(float(h), 4),
                "low": round(float(l), 4),
                "close": round(float(c), 4),
                "volume": int(v or 0),
            }
        )
    df5m = pd.DataFrame(rows5).drop_duplicates(subset=["ts_utc"]).sort_values("ts_utc").reset_index(drop=True)
    df5m.to_csv(DATA_DIR / "wti_5m_recent60d.csv", index=False)
    print(f"   Saved 5m CL=F bars: {len(df5m)}")


def quick_stats(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    m = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    xa, ya = x[m].to_numpy(float), y[m].to_numpy(float)
    n = len(xa)
    if n < 5:
        return {"n": n}
    rp, pp = stats.pearsonr(xa, ya)
    rs, ps = stats.spearmanr(xa, ya)
    nz = (xa != 0) & (ya != 0)
    inv_hit = float(np.mean(np.sign(xa[nz]) == -np.sign(ya[nz])) * 100.0) if np.any(nz) else None
    slope = float(np.polyfit(xa, ya, 1)[0])
    # Strategy return trading inverse to sign of x (if x < 0 go long y, if x > 0 go short y)
    strat = np.where(xa < 0, ya, np.where(xa > 0, -ya, 0.0))
    mean_bps = float(np.mean(strat) * 100.0)  # in bps if y is in %
    t_strat, p_strat = stats.ttest_1samp(strat, 0.0) if np.std(strat) > 0 else (0.0, 1.0)
    return {
        "n": int(n),
        "pearson_r": round(float(rp), 3),
        "pearson_p": round(float(pp), 4),
        "spearman_rho": round(float(rs), 3),
        "spearman_p": round(float(ps), 4),
        "slope_per_mbbl": round(slope, 4),
        "inverse_hit_rate_pct": round(inv_hit, 1) if inv_hit is not None else None,
        "gross_edge_bps_per_trade": round(mean_bps, 1),
        "edge_t_stat": round(float(t_strat), 2),
        "edge_p_val": round(float(p_strat), 4),
    }


def run_phase2_tests() -> dict[str, Any]:
    eia_23_25 = pd.read_csv(DATA_DIR / "eia_crude_inventories_2023_2025.csv")
    eia_26 = pd.read_csv(DATA_DIR / "eia_crude_inventories_2026_oos.csv")
    all_eia = pd.concat([eia_23_25, eia_26], ignore_index=True).sort_values("release_utc").reset_index(drop=True)

    wti_1d = pd.read_csv(DATA_DIR / "wti_daily_2023_2026.csv").sort_values("date_ny").reset_index(drop=True)
    brent_1d = pd.read_csv(DATA_DIR / "brent_daily_2023_2026.csv").sort_values("date_ny").reset_index(drop=True)
    wti_1h = pd.read_csv(DATA_DIR / "wti_1h_2025_2026.csv")
    brent_1h = pd.read_csv(DATA_DIR / "brent_1h_2025_2026.csv")
    wti_5m = pd.read_csv(DATA_DIR / "wti_5m_recent60d.csv")

    # Daily prep
    wti_1d["prev_close"] = wti_1d["close"].shift(1)
    wti_1d["ret_ov_pct"] = ((wti_1d["open"] / wti_1d["prev_close"]) - 1.0) * 100.0
    wti_1d["ret_oc_pct"] = ((wti_1d["close"] / wti_1d["open"]) - 1.0) * 100.0
    wti_1d["ret_cc_pct"] = ((wti_1d["close"] / wti_1d["prev_close"]) - 1.0) * 100.0
    b_map = brent_1d.set_index("date_ny")["close"]
    wti_1d["spread"] = wti_1d["close"] - wti_1d["date_ny"].map(b_map)
    wti_1d["spread_chg_1d"] = wti_1d["spread"] - wti_1d["spread"].shift(1)
    # Spread pct relative to WTI close so bps make sense
    wti_1d["spread_ret_pct"] = (wti_1d["spread_chg_1d"] / wti_1d["prev_close"]) * 100.0

    df = all_eia.merge(
        wti_1d[["date_ny", "open", "close", "prev_close", "ret_ov_pct", "ret_oc_pct", "ret_cc_pct", "spread_chg_1d", "spread_ret_pct"]],
        left_on="release_date",
        right_on="date_ny",
        how="left",
    )
    # Note: API forecast is often null on calendar, so compare API actual to either API forecast or EIA consensus forecast
    df["api_surp_mbbl"] = np.where(
        df["api_prior_forecast_mbbl"].notna(),
        df["api_prior_actual_mbbl"] - df["api_prior_forecast_mbbl"],
        df["api_prior_actual_mbbl"] - df["forecast_mbbl"],
    )

    # -------------------------------------------------------------------
    # Walk-Forward Out-of-Sample Expected EIA Model:
    # At release i (for i >= 52, i.e., starting 2024-01 through 2026-12),
    # fit OLS on strictly prior releases [0 .. i-1]:
    #   EIA_Actual ~ 1 + Forecast + API_Actual
    # Then compute strictly causal OOS shock:
    #   wf_eia_shock = Actual_i - E_prior[EIA | Forecast_i, API_i]
    # -------------------------------------------------------------------
    wf_pred = np.full(len(df), np.nan)
    for i in range(52, len(df)):
        hist = df.iloc[:i].dropna(subset=["actual_mbbl", "forecast_mbbl", "api_prior_actual_mbbl"])
        row = df.iloc[i]
        if len(hist) >= 30 and pd.notna(row["forecast_mbbl"]) and pd.notna(row["api_prior_actual_mbbl"]):
            Xh = np.column_stack([np.ones(len(hist)), hist["forecast_mbbl"].to_numpy(), hist["api_prior_actual_mbbl"].to_numpy()])
            yh = hist["actual_mbbl"].to_numpy()
            beta = np.linalg.pinv(Xh.T @ Xh) @ (Xh.T @ yh)
            wf_pred[i] = float(beta[0] + beta[1] * row["forecast_mbbl"] + beta[2] * row["api_prior_actual_mbbl"])

    df["wf_expected_eia_mbbl"] = wf_pred
    df["wf_unpriced_eia_shock_mbbl"] = df["actual_mbbl"] - df["wf_expected_eia_mbbl"]

    # -------------------------------------------------------------------
    # 1-Hour Exact Slicing across 2025-2026 (~100 weekly releases!)
    # -------------------------------------------------------------------
    wti_1h["dt_utc"] = pd.to_datetime(wti_1h["ts_utc"], utc=True)
    h_wti = wti_1h.set_index("dt_utc")

    brent_1h["dt_utc"] = pd.to_datetime(brent_1h["ts_utc"], utc=True)
    h_brent = brent_1h.set_index("dt_utc")

    # Let's slice Tuesday API & Wednesday EIA on 1h bars:
    # When EIA is on Wednesday (regular week), API is Tuesday 16:30 NY!
    # When EIA is on Thursday (Monday US holiday week), API is Wednesday 16:30 NY!
    # In general, API is released at 16:30 NY on (EIA_date - 1 day)!
    # Let's check exact 1h bars on API day (D_api = release_date - 1 day):
    # - 14:00 NY bar close (= 15:00 NY, post-pit): price around NYMEX settle
    # - 16:00 NY bar open (= 16:00 NY, 30m BEFORE API!)
    # - 16:00 NY bar close (= 17:00 NY, 30m AFTER API, right as Globex halts!)
    # - 18:00 NY bar open (= 18:00 NY, Globex reopen, 90m AFTER API!)
    # - Next day (EIA day) 10:00 NY bar open (30m BEFORE EIA!)
    # - EIA hour bar (`rel_utc.floor('h')`) open -> close (+30m/+60m post-EIA)
    # - EIA +4h close (NYMEX settle)

    slice_cols = {
        "api_pre_14_to_16_pct": [],      # BEFORE API comes out (14:00 NY open -> 16:00 NY open)
        "api_jump_16_to_17_pct": [],     # 16:00 NY open -> 17:00 NY close (contains 16:30 NY API release!)
        "api_halt_gap_17_to_18_pct": [], # 17:00 NY close -> 18:00 NY reopen
        "api_post17_to_eia10_pct": [],   # TRADABLE AFTER 17:00 NY: 17:00 NY close -> Wed 10:00 NY pre-EIA!
        "api_post18_to_eia10_pct": [],   # TRADABLE AT 18:00 REOPEN: 18:00 NY open -> Wed 10:00 NY pre-EIA!
        "api_post18_to_lon04_pct": [],   # 18:00 NY open -> 04:00 NY (London morning)
        "eia_bar_1h_pct": [],            # EIA release hour (open -> close)
        "eia_post1h_to_4h_pct": [],      # TRADABLE AFTER EIA HOUR: +30m post-EIA -> +4h NYMEX settle
        "eia_bar_4h_pct": [],            # Pre-EIA -> +4h
        "spread_eia_1h_pct": [],         # WTI - Brent 1h return diff on EIA hour
        "spread_eia_4h_pct": [],         # WTI - Brent 4h return diff on EIA
    }

    for _, r in df.iterrows():
        rel_utc = pd.Timestamp(r["release_utc"])
        rel_ny = rel_utc.tz_convert(NY)
        api_date = (rel_ny - pd.Timedelta(days=1)).date()

        ts_14 = pd.Timestamp(f"{api_date} 14:00:00", tz=NY).tz_convert("UTC")
        ts_16 = pd.Timestamp(f"{api_date} 16:00:00", tz=NY).tz_convert("UTC")
        ts_18 = pd.Timestamp(f"{api_date} 18:00:00", tz=NY).tz_convert("UTC")
        ts_04 = pd.Timestamp(f"{rel_ny.date()} 04:00:00", tz=NY).tz_convert("UTC")
        ts_eia0 = rel_utc.floor("h")
        ts_eia4 = ts_eia0 + pd.Timedelta(hours=4)

        p14_o = float(h_wti.loc[ts_14]["open"]) if ts_14 in h_wti.index else np.nan
        p16_o = float(h_wti.loc[ts_16]["open"]) if ts_16 in h_wti.index else np.nan
        p16_c = float(h_wti.loc[ts_16]["close"]) if ts_16 in h_wti.index else np.nan  # 17:00 NY!
        p18_o = float(h_wti.loc[ts_18]["open"]) if ts_18 in h_wti.index else np.nan   # 18:00 NY!
        p04_o = float(h_wti.loc[ts_04]["open"]) if ts_04 in h_wti.index else np.nan
        pe0_o = float(h_wti.loc[ts_eia0]["open"]) if ts_eia0 in h_wti.index else np.nan
        pe0_c = float(h_wti.loc[ts_eia0]["close"]) if ts_eia0 in h_wti.index else np.nan
        pe4_c = float(h_wti.loc[ts_eia4]["close"]) if ts_eia4 in h_wti.index else np.nan

        slice_cols["api_pre_14_to_16_pct"].append((p16_o / p14_o - 1) * 100 if np.isfinite(p14_o * p16_o) else np.nan)
        slice_cols["api_jump_16_to_17_pct"].append((p16_c / p16_o - 1) * 100 if np.isfinite(p16_o * p16_c) else np.nan)
        slice_cols["api_halt_gap_17_to_18_pct"].append((p18_o / p16_c - 1) * 100 if np.isfinite(p16_c * p18_o) else np.nan)
        slice_cols["api_post17_to_eia10_pct"].append((pe0_o / p16_c - 1) * 100 if np.isfinite(p16_c * pe0_o) else np.nan)
        slice_cols["api_post18_to_eia10_pct"].append((pe0_o / p18_o - 1) * 100 if np.isfinite(p18_o * pe0_o) else np.nan)
        slice_cols["api_post18_to_lon04_pct"].append((p04_o / p18_o - 1) * 100 if np.isfinite(p18_o * p04_o) else np.nan)
        slice_cols["eia_bar_1h_pct"].append((pe0_c / pe0_o - 1) * 100 if np.isfinite(pe0_o * pe0_c) else np.nan)
        slice_cols["eia_post1h_to_4h_pct"].append((pe4_c / pe0_c - 1) * 100 if np.isfinite(pe0_c * pe4_c) else np.nan)
        slice_cols["eia_bar_4h_pct"].append((pe4_c / pe0_o - 1) * 100 if np.isfinite(pe0_o * pe4_c) else np.nan)

        # Brent 1h on EIA
        be0_o = float(h_brent.loc[ts_eia0]["open"]) if ts_eia0 in h_brent.index else np.nan
        be0_c = float(h_brent.loc[ts_eia0]["close"]) if ts_eia0 in h_brent.index else np.nan
        be4_c = float(h_brent.loc[ts_eia4]["close"]) if ts_eia4 in h_brent.index else np.nan
        if np.isfinite(pe0_o * pe0_c * be0_o * be0_c):
            slice_cols["spread_eia_1h_pct"].append((pe0_c / pe0_o - 1) * 100 - (be0_c / be0_o - 1) * 100)
        else:
            slice_cols["spread_eia_1h_pct"].append(np.nan)
        if np.isfinite(pe0_o * pe4_c * be0_o * be4_c):
            slice_cols["spread_eia_4h_pct"].append((pe4_c / pe0_o - 1) * 100 - (be4_c / be0_o - 1) * 100)
        else:
            slice_cols["spread_eia_4h_pct"].append(np.nan)

    for k, v in slice_cols.items():
        df[k] = v

    # -------------------------------------------------------------------
    # 5-Minute Microstructure Audit (Sep-Dec 2026, ~9-10 releases)
    # -------------------------------------------------------------------
    wti_5m["dt_utc"] = pd.to_datetime(wti_5m["ts_utc"], utc=True)
    m5_idx = wti_5m.set_index("dt_utc")

    api_5m_records = []
    eia_5m_records = []
    for _, r in df[df["release_date"] >= "2026-09-25"].iterrows():
        rel_utc = pd.Timestamp(r["release_utc"])
        rel_ny = rel_utc.tz_convert(NY)
        api_date = (rel_ny - pd.Timedelta(days=1)).date()
        t_api = pd.Timestamp(f"{api_date} 16:30:00", tz=NY).tz_convert("UTC")

        # Check 5m around API 16:30 NY:
        # 16:25 open (5m before), 16:30 open (release!), 16:30 close (=16:35, +5m!), 16:40 close (=16:45, +15m!), 16:55 close (=17:00, +30m!)
        if (t_api - pd.Timedelta(minutes=5)) in m5_idx.index and t_api in m5_idx.index:
            p_1625 = float(m5_idx.loc[t_api - pd.Timedelta(minutes=5)]["close"])  # exact 16:30:00 NY price!
            p_1635 = float(m5_idx.loc[t_api]["close"])                            # +5m after API!
            p_1645 = float(m5_idx.loc[t_api + pd.Timedelta(minutes=10)]["close"]) if (t_api + pd.Timedelta(minutes=10)) in m5_idx.index else np.nan
            p_1655 = float(m5_idx.loc[t_api + pd.Timedelta(minutes=25)]["close"]) if (t_api + pd.Timedelta(minutes=25)) in m5_idx.index else np.nan
            api_5m_records.append(
                {
                    "date": r["release_date"],
                    "api_surp_mbbl": r["api_surp_mbbl"],
                    "first_5m_1630_1635_pct": round((p_1635 / p_1625 - 1) * 100, 4),
                    "next_25m_1635_1700_pct": round((p_1655 / p_1635 - 1) * 100, 4) if np.isfinite(p_1655) else None,
                    "total_30m_1630_1700_pct": round((p_1655 / p_1625 - 1) * 100, 4) if np.isfinite(p_1655) else None,
                }
            )

        # Check 5m around EIA 10:30 NY:
        if (rel_utc - pd.Timedelta(minutes=5)) in m5_idx.index and rel_utc in m5_idx.index:
            p_1025 = float(m5_idx.loc[rel_utc - pd.Timedelta(minutes=5)]["close"])  # exact 10:30:00 NY!
            p_1035 = float(m5_idx.loc[rel_utc]["close"])                            # +5m after EIA!
            p_1100 = float(m5_idx.loc[rel_utc + pd.Timedelta(minutes=25)]["close"]) if (rel_utc + pd.Timedelta(minutes=25)) in m5_idx.index else np.nan
            eia_5m_records.append(
                {
                    "date": r["release_date"],
                    "eia_surp_mbbl": r["surprise_mbbl"],
                    "wf_unpriced_shock_mbbl": round(float(r["wf_unpriced_eia_shock_mbbl"]), 3) if pd.notna(r["wf_unpriced_eia_shock_mbbl"]) else None,
                    "first_5m_1030_1035_pct": round((p_1035 / p_1025 - 1) * 100, 4),
                    "next_25m_1035_1100_pct": round((p_1100 / p_1035 - 1) * 100, 4) if np.isfinite(p_1100) else None,
                }
            )

    df.to_csv(DATA_DIR / "eia_wti_phase2_2023_2026.csv", index=False)

    # -------------------------------------------------------------------
    # Compile Phase 2 Results
    # -------------------------------------------------------------------
    res: dict[str, Any] = {}

    res["sample_counts"] = {
        "total_2023_2026": int(len(df)),
        "oos_2026_count": int((df["year"] == 2026).sum()),
        "1h_2025_2026_matched": int(df["eia_bar_1h_pct"].notna().sum()),
        "5m_recent_api_events": len(api_5m_records),
        "5m_recent_eia_events": len(eia_5m_records),
    }

    # Q1: Dissecting Tuesday's API Move (Where does the 67% come from? Pre-API, during 16:30-17:00, or AFTER 17:00/18:00?)
    res["q1_api_tradability_dissection"] = {
        "daily_globex_1430_to_1800_2023_2025": quick_stats(df[df["year"] <= 2025]["api_surp_mbbl"], df[df["year"] <= 2025]["ret_ov_pct"]),
        "daily_globex_1430_to_1800_2026_OOS": quick_stats(df[df["year"] == 2026]["api_surp_mbbl"], df[df["year"] == 2026]["ret_ov_pct"]),
        "daily_globex_1430_to_1800_ALL_2023_2026": quick_stats(df["api_surp_mbbl"], df["ret_ov_pct"]),
        # Now exact 1h breakdown across 2025-2026 (~100 weeks!):
        "1h_BEFORE_api_1400_to_1600_NY": quick_stats(df["api_surp_mbbl"], df["api_pre_14_to_16_pct"]),
        "1h_DURING_api_hour_1600_to_1700_NY": quick_stats(df["api_surp_mbbl"], df["api_jump_16_to_17_pct"]),
        "1h_HALT_GAP_1700_to_1800_NY": quick_stats(df["api_surp_mbbl"], df["api_halt_gap_17_to_18_pct"]),
        "1h_AFTER_1700_to_Wed1000_NY_TRADABLE": quick_stats(df["api_surp_mbbl"], df["api_post17_to_eia10_pct"]),
        "1h_AFTER_1800_to_Wed1000_NY_TRADABLE": quick_stats(df["api_surp_mbbl"], df["api_post18_to_eia10_pct"]),
        "1h_AFTER_1800_to_Lon0400_NY_TRADABLE": quick_stats(df["api_surp_mbbl"], df["api_post18_to_lon04_pct"]),
        # Large API surprises only (|API surprise| >= 2.5M bbl) — is post-18:00 drift stronger on big shocks?
        "1h_BIG_API_gte2_5M_1600_to_1700": quick_stats(
            df[df["api_surp_mbbl"].abs() >= 2.5]["api_surp_mbbl"],
            df[df["api_surp_mbbl"].abs() >= 2.5]["api_jump_16_to_17_pct"],
        ),
        "1h_BIG_API_gte2_5M_AFTER_1800_to_Wed1000": quick_stats(
            df[df["api_surp_mbbl"].abs() >= 2.5]["api_surp_mbbl"],
            df[df["api_surp_mbbl"].abs() >= 2.5]["api_post18_to_eia10_pct"],
        ),
    }

    # 5m speed check on API (how much happens in 16:30->16:35 vs 16:35->17:00?)
    df_api5 = pd.DataFrame(api_5m_records)
    if not df_api5.empty:
        res["q1_5m_speed_audit_api"] = {
            "first_5m_1630_to_1635": quick_stats(df_api5["api_surp_mbbl"], df_api5["first_5m_1630_1635_pct"]),
            "next_25m_1635_to_1700_TRADABLE": quick_stats(df_api5["api_surp_mbbl"], df_api5["next_25m_1635_1700_pct"]),
            "events": api_5m_records,
        }

    # Q2: Walk-Forward Unpriced EIA Shock (Actual - E_prior[EIA | Forecast, API])
    # Tested strictly on 2024-2026 (100% causal walk-forward!)
    res["q2_walkforward_unpriced_eia_shock"] = {
        "api_to_eia_r_2026_OOS": quick_stats(df[df["year"] == 2026]["api_prior_actual_mbbl"], df[df["year"] == 2026]["actual_mbbl"]),
        "stale_surprise_vs_1h_eia_bar_2025_2026": quick_stats(df["surprise_mbbl"], df["eia_bar_1h_pct"]),
        "wf_unpriced_shock_vs_1h_eia_bar_2025_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["eia_bar_1h_pct"]),
        "wf_unpriced_shock_vs_4h_eia_2025_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["eia_bar_4h_pct"]),
        "wf_unpriced_shock_vs_post1h_to_4h_TRADABLE": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["eia_post1h_to_4h_pct"]),
        "wf_unpriced_shock_vs_daily_oc_2024_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["ret_oc_pct"]),
        # What when EIA contradicts API strongly (|wf_unpriced_eia_shock| >= 2.5M bbl)?
        "big_wf_shock_gte2_5M_vs_1h_eia_bar": quick_stats(
            df[df["wf_unpriced_eia_shock_mbbl"].abs() >= 2.5]["wf_unpriced_eia_shock_mbbl"],
            df[df["wf_unpriced_eia_shock_mbbl"].abs() >= 2.5]["eia_bar_1h_pct"],
        ),
        "big_wf_shock_gte2_5M_vs_4h_eia": quick_stats(
            df[df["wf_unpriced_eia_shock_mbbl"].abs() >= 2.5]["wf_unpriced_eia_shock_mbbl"],
            df[df["wf_unpriced_eia_shock_mbbl"].abs() >= 2.5]["eia_bar_4h_pct"],
        ),
    }

    df_eia5 = pd.DataFrame(eia_5m_records)
    if not df_eia5.empty:
        res["q2_5m_speed_audit_eia"] = {
            "wf_shock_vs_first_5m_1030_1035": quick_stats(df_eia5["wf_unpriced_shock_mbbl"], df_eia5["first_5m_1030_1035_pct"]),
            "wf_shock_vs_next_25m_1035_1100": quick_stats(df_eia5["wf_unpriced_shock_mbbl"], df_eia5["next_25m_1035_1100_pct"]),
            "events": eia_5m_records,
        }

    # Q3: WTI - Brent Spread Out-of-Sample & Intraday + Transaction Cost Check
    # Typical round-trip cost on 2 futures legs (CL + BZ): ~2 ticks each = ~$0.04/bbl ≈ 5.5 bps of notional
    res["q3_wti_brent_spread_oos"] = {
        "daily_spread_2023_2025": quick_stats(df[df["year"] <= 2025]["surprise_mbbl"], df[df["year"] <= 2025]["spread_ret_pct"]),
        "daily_spread_2026_OOS": quick_stats(df[df["year"] == 2026]["surprise_mbbl"], df[df["year"] == 2026]["spread_ret_pct"]),
        "daily_spread_ALL_2023_2026": quick_stats(df["surprise_mbbl"], df["spread_ret_pct"]),
        "wf_shock_vs_daily_spread_2024_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["spread_ret_pct"]),
        "1h_spread_eia_hour_2025_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["spread_eia_1h_pct"]),
        "1h_spread_eia_4h_2025_2026": quick_stats(df["wf_unpriced_eia_shock_mbbl"], df["spread_eia_4h_pct"]),
        "cushing_chg_vs_1h_spread_4h_2025_2026": quick_stats(df["cushing_change_mbbl"], df["spread_eia_4h_pct"]),
    }

    (DATA_DIR / "phase2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    fetch_2026_calendar_and_prices()
    res = run_phase2_tests()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
