# WTI Satellite Eye Context & Physical Guardrails

Use this guide with `tools/wti_satellite_eye_cli.py` to interpret free satellite and operational weather signals for WTI (`CL=F`) and `WTI - Brent` without overclaiming.

## 1. What Free Satellite Feeds Can and Cannot See
- **What Works (High Signal-to-Noise)**:
  - **NASA FIRMS VIIRS (375m Infrared, NOAA-20 + NOAA-21)**: Reliably detects gas flaring in US shale basins (`permian_basin`, `eagle_ford`, `bakken_nd`) and combustion/flaring heat in PADD 3 `gulf_refineries` (Houston, Port Arthur, Lake Charles, Baton Rouge).
  - **Open-Meteo Operational Weather**: Catches upstream freeze-off conditions (`<= -7°C` in Midland/Permian, `<= -18°C` in Williston/Bakken) and Gulf Coast tropical/wind disruptions (`>= 55 km/h` at Port Arthur/Houston).
  - **Copernicus Data Space Ecosystem (CDSE STAC)**: Indexes all-weather **Sentinel-1 SAR** (~5×20m, 6-day revisit) and **Sentinel-2 Optical** (10m, 5-day revisit) scenes over Cushing, Houston, Hormuz, and Zhoushan.
- **What Does NOT Work**:
  - **Weekly Cushing Tank-Height Front-Running**: Cushing (`cushing_ok`) is an unheated storage terminal (zero VIIRS flaring). Optical 10m Sentinel-2 pixels are coarser than weekly floating-roof shadow shifts, and Sentinel-1's 6-day pass cycle is slower than commercial 0.3–3m satellites and pipeline gauges. **Never claim free satellite imagery can predict Wednesday EIA or Tuesday API surprises.**

## 2. How to Read `thermal_regime`
- `elevated_flaring_or_run` (`frp_vs_baseline_ratio >= 1.45`): Elevated thermal radiative power vs prior 6-day mean.
- `suppressed_or_potential_outage` (`ratio <= 0.45` AND `cloud_cover < 55%`): Clear-sky drop in thermal detections — inspect `gulf_refineries` for refinery outages/turnarounds or `permian_basin` for production disruptions.
- `cloud_obscured_drop` (`ratio <= 0.45` AND `cloud_cover >= 55%`): **False-positive filter** — infrared signal is blocked by cloud cover, not necessarily an operational shutdown.

## 3. WTI vs. EIA Weekly Report Context (2023–2026 Research)
- Tuesday `16:30 NY` API private release leaks ~58% of Wednesday EIA variance (`r = +0.76`) and moves Globex overnight before public news reacts.
- Wednesday `10:30 NY` EIA headline surprise has near-zero linear predictive power on WTI daily direction (~50%), though 10:00 NY release-hour volume jumps `+13.5%`.
- Physical disruptions (Permian freeze-offs, PADD 3 refinery outages, maritime chokepoints) move `CL=F` and `CL=F - BZ=F` independently of weekly consensus surprises.
