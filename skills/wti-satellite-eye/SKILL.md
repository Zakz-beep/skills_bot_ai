---
name: wti-satellite-eye
description: Free, zero-API-key WTI Satellite Eye monitoring NASA FIRMS VIIRS thermal/flaring (Permian, Bakken, Eagle Ford, US Gulf Coast refineries), Open-Meteo freeze-off/storm/cloud risk, and Copernicus CDSE STAC Sentinel-1 SAR & Sentinel-2 passes.
---

# WTI Satellite Eye Skill (Free Physical Oil Proxies)

Read `context/wti-satellite-eye.md` before interpreting thermal drops or storage imagery.
Uses `tools/wti_satellite_eye_cli.py` (100% read-only, zero API keys required).

## Quick Commands (Hermes VPS Terminal)

```bash
# 1. One-shot digest (Thermal + Weather/Freeze-Off + Copernicus STAC + WTI/Brent quote)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/wti_satellite_eye_cli.py scan --with-price

# 2. US or Global thermal/flaring anomaly scan (NASA FIRMS NOAA-20 + NOAA-21 VIIRS)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/wti_satellite_eye_cli.py thermal --scope us
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/wti_satellite_eye_cli.py thermal --scope global

# 3. Energy hub operational weather (Permian/Bakken freeze-off, Gulf storm wind, cloud cover)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/wti_satellite_eye_cli.py weather

# 4. Copernicus STAC latest Sentinel-1 SAR & Sentinel-2 passes
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/wti_satellite_eye_cli.py imagery --hub cushing_ok --days 14
```

## Guardrails & Interpretation
- **Cloud Confounding**: If `thermal_regime` is `cloud_obscured_drop` (high `latest_cloud_cover_pct >= 55%`), **never** report a refinery outage or well shut-in — thick clouds block VIIRS infrared.
- **Physical Supply vs Demand**:
  - Permian/Bakken freeze-off (`freeze_risk: true`) or sharp clear-sky flaring drop = **supply shock (bullish WTI)**.
  - US Gulf Coast refinery outage (`gulf_refineries` clear-sky `suppressed_or_potential_outage` or `storm_risk: true`) = **crude demand drop (bearish WTI, bullish crack spread)**.
- **Scope Limit**: Free public 10m–375m satellite data **cannot** measure weekly Cushing tank floating-roof height accurately enough to front-run Tuesday API or Wednesday EIA prints. Use this tool for physical disruption alerts and macro context only.
