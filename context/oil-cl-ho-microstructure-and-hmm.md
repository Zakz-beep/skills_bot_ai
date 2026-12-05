# AI Agent Context: Crude Oil (`CL` + `WTICO_USD`) & Heating Oil (`HO`) 1m Microstructure and HMM Benchmarks

> **Purpose:** Token-efficient operational guide for AI agents interpreting energy regimes, volatility forecasts, event reactions, and intraday strategies derived from 1-minute futures & CFD data (`2021–2026`). Full narrative and charts live in [research/oil_cl_ho_1m/README.md](../research/oil_cl_ho_1m/README.md).

---

## 1. Local `Data_market/` Parquet Schema & Caveats (Gitignored)
Large `.parquet` caches live locally in `Data_market/` (never commit to git):

| File | Rows | Range | Volume Semantics & Caveats |
|---|---|---|---|
| `CRUDEOIL_futures_1m_2021-01-01_2026-12-05.parquet` | `2,076,978` | `2021-01-03` – `2026-12-04` | **100% Real NYMEX Volume** (median `55`, `p90=288`, max `10,801` cts/min). Primary dataset. |
| `HEATINGOIL_futures_1m_2022-01-28_2026-12-05.parquet` | `1,207,582` | `2022-01-27` – `2026-12-04` | **100% Real Volume** (median `7`, `p90=42` cts/min). Quoted in **`$/gal`**: multiply by **`42.0`** for `$/bbl` crack spread (`HO * 42 - CL`). |
| `WTICO_USD_commodities_1m_2021-01-28_2026-12-05.parquet` | `1,935,005` | `2021-01-27` – `2026-12-04` | Spot CFD (`OANDA`). **`volume` is `0.0` in 100% of rows** — always use `trades` (tick count, median `34`) as liquidity proxy. |
| `HEATINGOIL_futures_1m_2022-01-01_2026-12-05.parquet` | `0 bytes` | — | **Corrupt / empty file — always ignore or skip.** |

**Data Hygiene Rules:**
- Always verify `dt_sec == 60.0` (or `dt_sec <= 600.0` for `5m` resamples) **after** calling `.pct_change()` on the full sorted series to guard against `17:00–17:59 NY` breaks and ~`180` intraday feed gaps.
- Trading day rollover is **`18:00 NY`** (`(ts_ny + 6h).date`). Filter incomplete days (`< 600` 1m bars for `CL`, `< 400` for `HO`) before computing daily realized volatility.

---

## 2. 2×2 Physical Macro Regime Matrix (`Model 4: Smoothed CL + HO EMA3 HMM`, `1d`)
Trained on `2022–2024` (`734`–`736` days), evaluated **strictly Out-of-Sample (`2025–2026`, `496` days)** with **causal forward-only filtering** (never forward-backward `predict_proba`!). Features: `[ret_cl_ema3, log_rv_5m_ema3, rs_skew_ema3, real_vol_z_ema3, crack_z_20d, crack_5d_chg]`.

| State | Macro Regime Label | Full Share (Avg Duration) | Mean `RV_5m` | Mean `HO Crack` (`z_20d`) | Mean `1d` / `20d` Fwd `CL` Return | Agent Action / Interpretation |
|---:|---|---:|---:|---:|---:|---|
| **0** | **Calm Weak-Crack (Defensif)** | `30.0%` (`9.7d`) | `27.6%` | `$31.1` (`-1.01`) | `-8.0 bps` / `-0.43%` (`40.4%` pos) | Refinery margin contracting; avoid aggressive unhedged `CL` longs. |
| **1** | **Calm Strong-Crack (Bullish Sehat)** | `30.4%` (`9.1d`) | `28.4%` | `$35.6` (`+1.09`) | `+5.1 bps` / **`+1.24%`** (`47.2%` pos) | Healthy distillate demand pulling crude higher; cleanest trend carry. |
| **2** | **High-Vol Crack Collapse (Distribusi)** | `25.9%` (`8.0d`) | `48.0%` | `$58.8` (`-0.71`) | `-3.1 bps` / **`-1.14%`** (`43.9%` pos) | Choppy distribution & margin compression; elevated tail risk (`45.0%`). |
| **3** | **High-Vol Crack Squeeze (Supply Shock Bull)** | `13.7%` (`5.8d`) | `55.6%` | `$67.8` (`+1.49`) | **`+30.2 bps`** / `+1.15%` (`48.5%` pos) | **NOT always a crash!** High vol driven by tight crack spread = bullish supply squeeze, `48.9%` tail jump prob. |

- **Statistical Separation (Kruskal-Wallis, `N=1,232`):** Volatility (`H=682.88, p=0.0`), Crack Z-score (`H=851.13, p=0.0`), 20d Forward Return (`H=7.64, p=0.0541`).
- **Golden Rule on Sub-1D Timeframes:** Do **NOT** deploy `4h` (`35.5` switches/mo, OOS `R²=0.153`) or `1h` (`46.3` switches/mo, OOS `R²=0.181`) HMM as a macro regime label—sub-1D HMM flips on Asia/London/NY session volatility cycles rather than physical macro regimes. Keep **`1d` Model 4** (`~3.4` switches/mo in 2026, median `72h`, OOS `R²=0.252`) as the macro compass.

---

## 3. Objective 10-Model OOS Benchmark (`2025–2026`, `N = 496`)
Weights: `25%` Vol `R²` + `25%` QLIKE (lower better) + `25%` Tail `ROC-AUC` (`|ret| > 2.5%`, base `29.4%`) + `12.5%` Vol-Target `Sharpe` + `12.5%` Vol Tracking Error (`Target 20%`).

| Rank | Model | Composite (`0–100`) | Vol `R²` | `QLIKE` | Tail `ROC-AUC` | VT Sharpe (`Track Err`) | Switch Rate |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **`GARCH(1,1) MLE`** | **`88.4`** | `0.413` | `0.2185` | `0.696` | `0.43` (`1.07%`) | `—` |
| 2 | **`Supervised ML: GBM + RF`** | `87.7` | `0.471` | `0.1869` | `0.695` | `0.44` (`2.72%`) | `—` |
| 3 | **`HAR-RV (Corsi 2009)`** | `87.5` | **`0.488`** | `0.1917` | `0.709` | `0.40` (`2.62%`) | `—` |
| 4 | **`Supervised ML: Ridge + Logit`** | `86.8` | `0.483` | **`0.1858`** | `0.720` | `0.36` (`2.40%`) | `—` |
| 5 | `Naive Persistence (RV_t)` | `80.9` | `0.343` | `0.2013` | **`0.721`** | `0.42` (`2.97%`) | `—` |
| 6 | `EWMA RiskMetrics (λ=0.94)` | `75.7` | `0.330` | `0.2625` | `0.698` | `0.39` (`1.64%`) | `—` |
| 7 | `Static GMM (Same Feats, No Markov)` | `48.8` | `0.211` | `0.4110` | `0.645` | **`0.45`** (`3.74%`) | `34.1%` |
| 8 | `Classic HMM (M1: Daily OHLC)` | `48.4` | `0.198` | `0.4163` | `0.678` | `0.40` (`3.77%`) | `5.2%` |
| 9 | **`Latest HMM (M4: CL+HO EMA3)`** | **`48.2`** | **`0.252`** | **`0.3662`** | **`0.679`** | `0.30` (`3.29%`) | `12.7%` |
| 10 | `Rolling Quantile Rule (4-Bin)` | `2.5` | `0.044` | `0.5992` | `0.555` | `0.33` (`4.23%`) | `47.2%` |

**Production Architecture Rule:**
- **Never** replace continuous volatility predictors (`HAR-RV`, `GARCH(1,1)`, `Ridge`) with a 4-state discrete HMM for continuous position sizing or stop-loss calibration (`HAR-RV R² = 0.488` vs `HMM R² = 0.252`).
- **Do** use `Latest HMM (M4)` when an agent needs a **discrete macro/fundamental context label** (`Weak-Crack` vs `Crack-Squeeze`) and beats `Static GMM` (`12.7%` vs `34.1%` switch rate, `QLIKE 0.3662` vs `0.4110`).

---

## 4. Verified Intraday/Swing Alpha Edges vs Debunked Myths (`2021–2026`, 1m Intra-Bar SL/TP)
- **Verified OOS Winners:**
  1. **`Kalman-Divergent Fade` (`CL` 1m Futures, `2 bps` cost):** `10:00 -> 14:25 NY` (`SL 1.2%`, `TP 2.0%`) fading `09:00–09:59` move opposing causal 1h Kalman slope. Full `599` trades **`+79.36%`** (`Sharpe 0.88`, `p = 0.0306`); **OOS `2024–2026` `Sharpe 0.97`, `Max DD -9.51%`, `PF 1.26`**. Adding Session VWAP stretch (`+47.38%` IS) raises `PF` to `1.28` (`p = 0.0222`).
  2. **`HO-CL Crack Mean-Reversion Pair` (`+0.5 HO / -0.5 CL` vs reverse at `|crack_z_60d| >= 1.5`, net `4 bps`):** Full `2022–2026` **`+57.30%`** (`Sharpe 0.85`, `Max DD -10.87%`); OOS `2024–2026` **`+27.47%` (`Sharpe 0.80`)**.
  3. **Weekly `HO` -> `CL` Lead-Lag (`N = 1,227`):** `ho_minus_cl_5d` positively predicts forward `CL` `5d` (`r=+0.1106, p=0.0001`) and `20d` (`r=+0.1372, p=0.0`). On 1m ticks, `CL` slightly leads `HO` (`r=+0.0738`).
- **Debunked / Do Not Deploy:** `15m ORB Breakout` (`-47.37%`), `15m ORB Fade` (`-35.17%`), `Pure Session VWAP ±2 SD MR` without Kalman (`-36.39%`), and **entering EIA `10:30 NY` late (`10:31 -> 11:30 NY`)**: directional surprise alpha (`+1m` hit `66.5%`, Big Shock `69.2%`) **dies completely by `+15m` (`50.0%`)**, and late `10:31` entries suffer significant reversion (**`-0.143%` on Big Shock, `p = 0.0101`**).
- **Execution Liquidity (*Kyle's Lambda*):** Execute **`CL`** during `09:00–11:00 NY` (`2.06–2.18 bps/100 cts`) or `14:00 NY` (`2.24 bps/100`); execute **`HO`** at `14:00 NY` settlement (`17.3%` daily vol, `13.63 bps/100`). **Avoid `HO` market orders in Asian hours (`18:00–02:00 NY`, `94–121 bps/100`).**
