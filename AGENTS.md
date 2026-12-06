# AI Agent Context — `skills_bot_ai` (Hermes Quant & Data Toolkit)

This repository provides **token-efficient CLI tools, zero-dependency MCP servers, and `agentskills.io`-compatible skills** for AI agents (Hermes, Claude, Codex, Antigravity).

## Core Principles for Agents
1. **Minimize Token Waste**: Always prefer `--format compact` (default) and `--tail` / `--limit` flags. Never dump raw 1,000-row tables or full options chains into context.
2. **Single-Fetch First**: Use `alpaca_options_cli.py analyze <SYM>` instead of 5 separate calls when you need multiple options models.
3. **Read-Only & Safe**:
   - `db_cli.py` opens SQLite in strict `mode=ro` and rejects any write SQL (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`).
   - `hyperliquid_cli.py`, `yfinance_cli.py`, `macro_cli.py`, `wti_satellite_eye_cli.py`, `oil_hmm_cli.py`, `spx_regime_cli.py`, and `alpaca_options_cli.py` are **100% read-only** (no order execution).
4. **No Synthetic Data**: Never fabricate prices, Greeks, OI, or timestamps when an API or DB returns `null` or errors. Report provenance and gaps explicitly.
5. **Secrets**: Keep API keys in `.env` (gitignored). Never print or log credentials.

## Available Skills & Tools
| Skill | CLI Tool | Purpose |
|---|---|---|
| `alpaca-options-quant` | `alpaca_options_cli.py` | GEX, IV Skew, 3D Term Surface, eSSVI, Heston |
| `hyperliquid-ohlcv` | `tools/hyperliquid_cli.py` | Hyperliquid perp/spot OHLCV, funding APR, OI, L2 book |
| `kalman-orb-indicator` | `tools/kalman_orb_cli.py` | 2-state Kalman Filter trend/z-score + ORB breakout levels |
| `cross-asset-graph` | `tools/cross_asset_graph_cli.py` | Linear & non-linear (dCor, tail, vol spillover) multi-asset graph |
| `quant-param-lab` | `tools/param_lab_cli.py` | Free-parameter sweep & what-if sandbox (Kalman, Heston, eSSVI) |
| `hermes-cron-briefing` | `tools/cron_briefing_cli.py` | One-shot aggregator for Hermes scheduled Telegram cron jobs |
| `sqlite-db-inspector` | `tools/db_cli.py` | Read-only SQLite discovery, schema, profiling, SQL query |
| `yfinance-ohlcv` | `tools/yfinance_cli.py` | Equities/ETFs/FX OHLCV, realized vol (20d/60d), quotes |
| `macro-economic-calendar` | `tools/macro_cli.py` | Cross-asset macro regime (`VIX`, `10Y`, `2Y/3M`, `DXY`, `SPY`, `GLD`, `WTI`, `BTC`) |
| `wti-satellite-eye` | `tools/wti_satellite_eye_cli.py` | Free WTI physical proxies (NASA VIIRS thermal/flaring, Open-Meteo freeze/storm, Copernicus STAC) |
| `oil-hmm-regime` | `tools/oil_hmm_cli.py` | Specialized Multivariate Gaussian HMM for WTI (`CL=F`) & Brent (`BZ=F`) regimes + parameter optimizer |
| `spx-sure-regime` | `tools/spx_regime_cli.py` | SPX Unified Regime Engine (`SURE`): `R0..R4` causal labeling (`HMM`+`US10Y`+`BOCPD`), `HAR-RV+VIX` gauge & `Core-Satellite 70/30` allocation |

## Deep Context Files
- [Cross-Asset Knowledge Graph Context](context/cross-asset-knowledge-graph.md)
- [Market Data Conventions](context/market-data-conventions.md)
- [Quant Formulas & Guardrails](context/quant-formulas-and-guardrails.md)
- [WTI Satellite Eye Context](context/wti-satellite-eye.md)
- [Oil CL+HO 1m Microstructure & HMM Benchmark Context](context/oil-cl-ho-microstructure-and-hmm.md)
- [Natural Gas Quantitative Anatomy Context](context/natgas-quant-anatomy.md)
- [SPX Unified Regime Engine (SURE) Context](context/spx-sure-regime.md)

## Research Reports & Local Market Data
- **Equitas (`SPX + VIX + US10Y + Macro`) 13-Model Regime Benchmark, RL Audit & SURE Engine:** [`research/equitas_spx_regime/README.md`](research/equitas_spx_regime/README.md) (structured outputs in `research/equitas_spx_regime/results/`).
- **Oil (`CL` + `HO`) 1m Futures, 10-Model HMM Benchmark & Intraday VWAP Study:** [`research/oil_cl_ho_1m/README.md`](research/oil_cl_ho_1m/README.md) (structured outputs in `research/oil_cl_ho_1m/results/`).
- **US Natural Gas (`NG=F` / `UNG` / Regional EIA / CFTC COT) Deep Study:** [`research/natgas/README.md`](research/natgas/README.md) (structured JSON in `research/natgas/data/`).
- **Large Local Market Caches (`Data_market/`):** Gitignored high-frequency `.parquet` files (`CRUDEOIL_futures_1m`, `HEATINGOIL_futures_1m`, `WTICO_USD_commodities_1m`). Always read `context/oil-cl-ho-microstructure-and-hmm.md` before running scripts against `Data_market/`.
