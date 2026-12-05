"""Free, zero-API-key WTI "Satellite Eye" CLI for AI agents (Hermes, Claude, Codex, Antigravity).

Monitors physical oil-market supply/demand proxies using 100% free public satellite & weather feeds:
1. Thermal / Flaring & Refinery Eye (NASA FIRMS NOAA-20/21 VIIRS 7-day US & 24h Global CSVs)
2. Weather / Freeze-Off / Storm & Cloud-Confounding Eye (Open-Meteo API)
3. SAR & Optical Pass Catalog (Copernicus Data Space Ecosystem STAC API: Sentinel-1 GRD & Sentinel-2 L2A)

Strictly read-only. Never fabricates data when an upstream feed is unavailable.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; skills-bot-ai/1.0)"}

FIRMS_US_7D_URLS = {
    "noaa20": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_USA_contiguous_and_Hawaii_7d.csv",
    "noaa21": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_USA_contiguous_and_Hawaii_7d.csv",
}
FIRMS_GLOBAL_24H_URLS = {
    "noaa20": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Global_24h.csv",
}
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1/search"

# Bounding boxes: (west, south, east, north) and representative center (lat, lon)
THERMAL_HUBS_US: dict[str, dict[str, Any]] = {
    "permian_basin": {
        "name": "Permian Basin (TX/NM Upstream Flaring)",
        "role": "us_crude_supply",
        "bbox": (-104.20, 31.00, -101.20, 32.80),
        "center": (31.99, -102.08),
    },
    "gulf_refineries": {
        "name": "US Gulf Coast Refineries (Houston/Port Arthur/Lake Charles)",
        "role": "padd3_refinery_demand",
        "bbox": (-95.40, 29.50, -91.00, 30.60),
        "center": (29.89, -93.93),
    },
    "eagle_ford": {
        "name": "Eagle Ford Shale (South TX Flaring)",
        "role": "us_crude_supply",
        "bbox": (-99.50, 28.00, -97.20, 29.50),
        "center": (28.75, -98.35),
    },
    "bakken_nd": {
        "name": "Bakken Shale (Williston Basin ND)",
        "role": "us_crude_supply",
        "bbox": (-104.00, 47.40, -102.20, 48.60),
        "center": (48.15, -103.62),
    },
}

THERMAL_HUBS_GLOBAL: dict[str, dict[str, Any]] = {
    "persian_gulf_oil": {
        "name": "Persian Gulf Upstream & Terminals (Saudi/Kuwait/Basra)",
        "role": "opec_supply",
        "bbox": (47.00, 25.00, 51.00, 31.00),
    },
    "strait_of_hormuz": {
        "name": "Strait of Hormuz & Fujairah Corridor",
        "role": "maritime_chokepoint",
        "bbox": (55.00, 24.80, 57.50, 27.20),
    },
    "rotterdam_ara": {
        "name": "Rotterdam / ARA Refining Hub",
        "role": "europe_refinery_demand",
        "bbox": (3.80, 51.75, 4.60, 52.10),
    },
}

WEATHER_HUBS: dict[str, dict[str, Any]] = {
    "permian_basin": {"name": "Permian Basin (Midland TX)", "lat": 31.99, "lon": -102.08, "freeze_thresh_c": -7.0, "storm_kmh": 70.0},
    "eagle_ford": {"name": "Eagle Ford (South TX)", "lat": 28.75, "lon": -98.35, "freeze_thresh_c": -5.0, "storm_kmh": 65.0},
    "bakken_nd": {"name": "Bakken (Williston ND)", "lat": 48.15, "lon": -103.62, "freeze_thresh_c": -18.0, "storm_kmh": 70.0},
    "cushing_ok": {"name": "Cushing WTI Hub (OK)", "lat": 35.98, "lon": -96.77, "freeze_thresh_c": -10.0, "storm_kmh": 65.0},
    "gulf_refineries": {"name": "Gulf Refineries (Port Arthur TX)", "lat": 29.89, "lon": -93.93, "freeze_thresh_c": -2.0, "storm_kmh": 55.0},
}

IMAGERY_HUBS: dict[str, dict[str, Any]] = {
    "cushing_ok": {"name": "Cushing, OK Tank Farm", "bbox": [-96.85, 35.90, -96.65, 36.05]},
    "houston_ship_channel": {"name": "Houston Ship Channel & Baytown", "bbox": [-95.25, 29.65, -94.90, 29.85]},
    "port_arthur": {"name": "Port Arthur / Beaumont Refineries", "bbox": [-94.15, 29.80, -93.85, 30.10]},
    "permian_basin": {"name": "Midland / Permian Core", "bbox": [-102.30, 31.85, -101.85, 32.15]},
    "strait_of_hormuz": {"name": "Strait of Hormuz", "bbox": [56.10, 26.00, 56.65, 26.60]},
    "zhoushan_china": {"name": "Zhoushan Oil Storage Terminals (China)", "bbox": [121.95, 29.90, 122.40, 30.25]},
}


def _fetch_text(url: str, timeout: float = 25.0) -> str:
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def _fetch_json(url: str, *, method: str = "GET", params: dict[str, Any] | None = None, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> Any:
    if method == "POST":
        resp = requests.post(url, json=payload, headers=_HEADERS, timeout=timeout)
    else:
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_weather_monitor() -> dict[str, Any]:
    """Fetch current & 3-day operational weather (freeze-off, Gulf storm wind, cloud cover) via Open-Meteo."""
    hub_keys = list(WEATHER_HUBS.keys())
    lats = ",".join(str(WEATHER_HUBS[k]["lat"]) for k in hub_keys)
    lons = ",".join(str(WEATHER_HUBS[k]["lon"]) for k in hub_keys)

    raw = _fetch_json(
        OPEN_METEO_URL,
        params={
            "latitude": lats,
            "longitude": lons,
            "current": "temperature_2m,wind_speed_10m,cloud_cover",
            "daily": "temperature_2m_min,wind_speed_10m_max,cloud_cover_mean",
            "past_days": 2,
            "forecast_days": 3,
            "timezone": "UTC",
        },
    )
    items = raw if isinstance(raw, list) else [raw]

    hubs_out = {}
    alerts = []
    for k, item in zip(hub_keys, items):
        meta = WEATHER_HUBS[k]
        cur = item.get("current") or {}
        daily = item.get("daily") or {}
        times = daily.get("time") or []
        tmins = daily.get("temperature_2m_min") or []
        wmaxs = daily.get("wind_speed_10m_max") or []
        clouds = daily.get("cloud_cover_mean") or []

        # Forecast window is the last 3 days (today + next 2 days)
        fc_tmins = [float(x) for x in tmins[-3:] if x is not None]
        fc_wmaxs = [float(x) for x in wmaxs[-3:] if x is not None]
        min_fc_c = min(fc_tmins) if fc_tmins else None
        max_fc_wind = max(fc_wmaxs) if fc_wmaxs else None

        freeze_risk = min_fc_c is not None and min_fc_c <= meta["freeze_thresh_c"]
        storm_risk = max_fc_wind is not None and max_fc_wind >= meta["storm_kmh"]
        if freeze_risk:
            alerts.append(f"{k}:freeze_off_risk(min={min_fc_c:.1f}C)")
        if storm_risk:
            alerts.append(f"{k}:high_wind_risk(max={max_fc_wind:.1f}kmh)")

        cloud_by_day = {str(t): int(c) if c is not None else None for t, c in zip(times, clouds)}
        hubs_out[k] = {
            "name": meta["name"],
            "temp_c": cur.get("temperature_2m"),
            "wind_kmh": cur.get("wind_speed_10m"),
            "cloud_cover_pct": cur.get("cloud_cover"),
            "fc_3d_min_temp_c": round(min_fc_c, 1) if min_fc_c is not None else None,
            "fc_3d_max_wind_kmh": round(max_fc_wind, 1) if max_fc_wind is not None else None,
            "freeze_risk": freeze_risk,
            "storm_risk": storm_risk,
            "daily_cloud_cover_pct": cloud_by_day,
        }

    return {
        "source": "open_meteo",
        "asof_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "alerts": alerts,
        "hubs": hubs_out,
    }


def _classify_thermal_regime(ratio: float | None, latest_cloud_pct: int | None) -> str:
    if ratio is None:
        return "insufficient_baseline"
    if ratio >= 1.45:
        return "elevated_flaring_or_run"
    if ratio <= 0.45:
        if latest_cloud_pct is not None and latest_cloud_pct >= 55:
            return "cloud_obscured_drop"
        return "suppressed_or_potential_outage"
    return "normal"


def fetch_thermal_monitor(
    *,
    scope: str = "us",
    sensors: tuple[str, ...] = ("noaa20", "noaa21"),
    weather_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan NASA FIRMS VIIRS thermal/flaring detections over US oil hubs (7d) or Global hubs (24h)."""
    if scope == "global":
        frames = []
        used_sources = []
        for s_name, url in FIRMS_GLOBAL_24H_URLS.items():
            txt = _fetch_text(url, timeout=35.0)
            df_part = pd.read_csv(io.StringIO(txt))
            if not df_part.empty:
                df_part["_feed"] = s_name
                frames.append(df_part)
                used_sources.append(s_name)
        if not frames:
            raise ValueError("No global VIIRS thermal records returned.")
        df = pd.concat(frames, ignore_index=True)
        hubs_out = {}
        for key, meta in THERMAL_HUBS_GLOBAL.items():
            w, s, e, n = meta["bbox"]
            sub = df[(df["longitude"] >= w) & (df["longitude"] <= e) & (df["latitude"] >= s) & (df["latitude"] <= n)]
            hubs_out[key] = {
                "name": meta["name"],
                "role": meta["role"],
                "detections_24h": int(len(sub)),
                "total_frp_mw_24h": round(float(sub["frp"].sum()), 2) if not sub.empty else 0.0,
                "max_frp_mw": round(float(sub["frp"].max()), 2) if not sub.empty else 0.0,
            }
        return {
            "source": "nasa_firms_viirs_global_24h",
            "feeds": used_sources,
            "date_range": [str(df["acq_date"].min()), str(df["acq_date"].max())],
            "hubs": hubs_out,
        }

    # Default: US 7-day rolling window (NOAA-20 + NOAA-21)
    frames = []
    used_sources = []
    for s_name in sensors:
        url = FIRMS_US_7D_URLS.get(s_name)
        if not url:
            continue
        try:
            txt = _fetch_text(url, timeout=25.0)
            df_part = pd.read_csv(io.StringIO(txt))
            if not df_part.empty:
                df_part["_feed"] = s_name
                frames.append(df_part)
                used_sources.append(s_name)
        except Exception:
            continue

    if not frames:
        raise ValueError("Unable to fetch NASA FIRMS US VIIRS thermal feeds.")

    df = pd.concat(frames, ignore_index=True)
    df["acq_date"] = df["acq_date"].astype(str)
    all_dates = sorted(df["acq_date"].unique().tolist())
    latest_day = all_dates[-1]
    prior_days = all_dates[:-1]

    w_hubs = (weather_data or {}).get("hubs") or {}
    hubs_out = {}
    anomalies = []

    for key, meta in THERMAL_HUBS_US.items():
        w, s, e, n = meta["bbox"]
        sub = df[(df["longitude"] >= w) & (df["longitude"] <= e) & (df["latitude"] >= s) & (df["latitude"] <= n)]

        daily_counts = {d: int((sub["acq_date"] == d).sum()) for d in all_dates}
        daily_frp = {d: round(float(sub.loc[sub["acq_date"] == d, "frp"].sum()), 1) for d in all_dates}

        latest_cnt = daily_counts[latest_day]
        latest_frp = daily_frp[latest_day]
        base_cnt = float(np.mean([daily_counts[d] for d in prior_days])) if prior_days else None
        base_frp = float(np.mean([daily_frp[d] for d in prior_days])) if prior_days else None

        cnt_ratio = round(latest_cnt / base_cnt, 2) if (base_cnt is not None and base_cnt >= 1.0) else None
        frp_ratio = round(latest_frp / base_frp, 2) if (base_frp is not None and base_frp >= 1.0) else None

        cloud_map = (w_hubs.get(key) or {}).get("daily_cloud_cover_pct") or {}
        latest_cloud = cloud_map.get(latest_day)
        regime = _classify_thermal_regime(frp_ratio if frp_ratio is not None else cnt_ratio, latest_cloud)

        if regime in ("elevated_flaring_or_run", "suppressed_or_potential_outage"):
            anomalies.append(f"{key}:{regime}(ratio={frp_ratio or cnt_ratio})")

        hubs_out[key] = {
            "name": meta["name"],
            "role": meta["role"],
            "latest_date": latest_day,
            "latest_detections": latest_cnt,
            "latest_frp_mw": latest_frp,
            "baseline_avg_detections": round(base_cnt, 1) if base_cnt is not None else None,
            "baseline_avg_frp_mw": round(base_frp, 1) if base_frp is not None else None,
            "frp_vs_baseline_ratio": frp_ratio,
            "latest_cloud_cover_pct": latest_cloud,
            "thermal_regime": regime,
            "daily_tail_counts": {d: daily_counts[d] for d in all_dates[-5:]},
        }

    return {
        "source": "nasa_firms_viirs_us_7d",
        "feeds": used_sources,
        "date_range": [all_dates[0], all_dates[-1]],
        "anomalies": anomalies,
        "hubs": hubs_out,
        "guardrail": "VIIRS infrared detections are attenuated by thick clouds; verify cloud_cover_pct before inferring a physical outage.",
    }


def fetch_imagery_catalog(
    hub: str = "cushing_ok",
    *,
    days_back: int = 14,
    limit: int = 4,
    bbox_override: list[float] | None = None,
) -> dict[str, Any]:
    """Query free Copernicus Data Space Ecosystem STAC catalog for latest Sentinel-1 SAR & Sentinel-2 optical passes."""
    if bbox_override:
        bbox = bbox_override
        hub_name = "custom_bbox"
    else:
        info = IMAGERY_HUBS.get(hub)
        if not info:
            raise ValueError(f"Unknown imagery hub '{hub}'. Valid: {', '.join(IMAGERY_HUBS)}")
        bbox = info["bbox"]
        hub_name = info["name"]

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=max(days_back, 1))
    dt_range = f"{start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}/{end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}"

    out_collections: dict[str, list[dict[str, Any]]] = {}
    for col in ("sentinel-1-grd", "sentinel-2-l2a"):
        data = _fetch_json(
            CDSE_STAC_URL,
            method="POST",
            payload={"collections": [col], "bbox": bbox, "datetime": dt_range, "limit": limit},
        )
        feats = data.get("features") or []
        scenes = []
        for f in feats:
            props = f.get("properties") or {}
            scenes.append(
                {
                    "id": f.get("id"),
                    "datetime": props.get("datetime"),
                    "platform": props.get("platform") or props.get("constellation"),
                    "cloud_cover_pct": round(float(props["eo:cloud_cover"]), 1) if props.get("eo:cloud_cover") is not None else None,
                }
            )
        out_collections[col] = scenes

    return {
        "source": "copernicus_cdse_stac",
        "hub": hub if not bbox_override else "custom",
        "name": hub_name,
        "bbox": bbox,
        "window_days": days_back,
        "sentinel_1_sar": out_collections.get("sentinel-1-grd", []),
        "sentinel_2_optical": out_collections.get("sentinel-2-l2a", []),
    }


def run_full_scan(*, include_price: bool = False) -> dict[str, Any]:
    """One-shot WTI Satellite Eye digest for Hermes agents."""
    out: dict[str, Any] = {
        "asof_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    }

    weather = None
    try:
        weather = fetch_weather_monitor()
        out["weather"] = weather
    except Exception as exc:
        out["weather"] = {"error": str(exc)}

    try:
        out["thermal"] = fetch_thermal_monitor(scope="us", weather_data=weather)
    except Exception as exc:
        out["thermal"] = {"error": str(exc)}

    imagery_summary = {}
    for hub_key in ("cushing_ok", "houston_ship_channel"):
        try:
            cat = fetch_imagery_catalog(hub_key, days_back=10, limit=2)
            imagery_summary[hub_key] = {
                "latest_sar_s1": cat["sentinel_1_sar"][:1],
                "latest_optical_s2": cat["sentinel_2_optical"][:1],
            }
        except Exception as exc:
            imagery_summary[hub_key] = {"error": str(exc)}
    out["imagery_catalog"] = imagery_summary

    if include_price:
        try:
            import yfinance_cli
            quotes = yfinance_cli.fetch_quotes(["CL=F", "BZ=F"])["quotes"]
            by_s = {q["symbol"]: q for q in quotes}
            wti_px = (by_s.get("CL=F") or {}).get("price")
            brent_px = (by_s.get("BZ=F") or {}).get("price")
            out["market_context"] = {
                "wti": by_s.get("CL=F"),
                "brent": by_s.get("BZ=F"),
                "wti_brent_spread": round(wti_px - brent_px, 2) if (wti_px is not None and brent_px is not None) else None,
            }
        except Exception as exc:
            out["market_context"] = {"error": str(exc)}

    out["assumptions"] = (
        "Free-tier physical proxy (VIIRS 375m thermal + Open-Meteo + Copernicus STAC). "
        "Tracks refinery/flaring anomalies & freeze-off risk; NOT high-res weekly tank-height estimation."
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wti_satellite_eye_cli",
        description="Free WTI Satellite Eye CLI (NASA VIIRS Thermal, Open-Meteo Freeze/Cloud, Copernicus STAC).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="One-shot WTI Satellite Eye digest (Thermal + Weather + Copernicus STAC)")
    p_scan.add_argument("--with-price", action="store_true", help="Attach live WTI/Brent quote & spread")
    p_scan.add_argument("--format", choices=("compact", "json"), default="compact")

    p_th = sub.add_parser("thermal", help="NASA FIRMS VIIRS thermal/flaring scan over US or Global oil hubs")
    p_th.add_argument("--scope", choices=("us", "global"), default="us")
    p_th.add_argument("--format", choices=("compact", "json"), default="compact")

    p_wx = sub.add_parser("weather", help="Open-Meteo freeze-off, Gulf storm wind & cloud cover monitor")
    p_wx.add_argument("--format", choices=("compact", "json"), default="compact")

    p_im = sub.add_parser("imagery", help="Copernicus CDSE STAC latest Sentinel-1 SAR & Sentinel-2 passes")
    p_im.add_argument("--hub", default="cushing_ok", choices=tuple(IMAGERY_HUBS.keys()))
    p_im.add_argument("--days", type=int, default=14)
    p_im.add_argument("--limit", type=int, default=4)
    p_im.add_argument("--bbox", default=None, help="Optional custom W,S,E,N bbox")
    p_im.add_argument("--format", choices=("compact", "json"), default="compact")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "scan":
            out = run_full_scan(include_price=args.with_price)
        elif args.cmd == "thermal":
            wx = None
            if args.scope == "us":
                try:
                    wx = fetch_weather_monitor()
                except Exception:
                    wx = None
            out = fetch_thermal_monitor(scope=args.scope, weather_data=wx)
        elif args.cmd == "weather":
            out = fetch_weather_monitor()
        elif args.cmd == "imagery":
            bbox_ov = [float(x) for x in args.bbox.split(",")] if args.bbox else None
            if bbox_ov is not None and len(bbox_ov) != 4:
                raise ValueError("--bbox must have 4 comma-separated floats: west,south,east,north")
            out = fetch_imagery_catalog(args.hub, days_back=args.days, limit=args.limit, bbox_override=bbox_ov)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")

        print(json.dumps(out, indent=2 if args.format == "json" else None, separators=(",", ":") if args.format == "compact" else None, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
