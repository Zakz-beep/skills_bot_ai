# AI Agent Context: US Natural Gas (`NG=F` & ETF Ecosystem) Quantitative Anatomy (`2023–2026`)

> **Purpose:** Concise behavioral rules and empirical guardrails for AI agents analyzing US Natural Gas futures (`NG=F`), ETFs (`UNG`, `UNL`, `BOIL`, `KOLD`), equities (`EQT`, `LNG`), EIA regional storage, weather revisions, and CFTC COT positioning. Full report and charts live in [research/natgas/README.md](../research/natgas/README.md).

---

## 1. Volatility, Roll Decay & Instrument Selection (`2023–2026`)
Never assume `NG=F` behaves like crude oil (`CL=F`) or that commodity ETFs track front futures over multi-week holds:
- **"Widowmaker" Tail Profile (`NG=F` vs `CL=F`):** `NG=F` annualized vol is **`79.4%`** (nearly 2× `CL=F`'s `40.0%`), peaking in **January at `150.9%`** annualized vol (`9.66%` avg daily range), with extreme fat tails (`kurtosis = 30.38`, `p99` daily move `15.72%`, max DD `-66.2%`). Monthly expiry window (`day_of_month 24–28`) amplifies `|ret| > 8%` jump frequency by `1.64×` (`8.12%` vs `4.96%`, range `p=0.0218`).
- **ETF Contango & Volatility Bleed:**
  - `UNG` (Front ETF): **`-80.44%`** (`Max DD -82.99%`) while `NG=F` fell only `-10.13%`.
  - `UNL` (12M Equal-Weight Strip): Still fell **`-67.17%`** (`Max DD -68.77%`). Pair trade `Long UNL / Short UNG` failed (`-22.36%` beta-matched net after `3%` borrow fee).
  - `BOIL` (+2x Daily): **`-99.38%`** (`Max DD -99.47%`). `KOLD` (-2x Daily): `+73.22%` only due to structural gas collapse, yet still suffered **`-84.34%` Max DD**.
  - **Superior Long Expressions:** Producer `EQT` (**`+67.20%`**, vol `34.6%`, Max DD `-31.6%`) and LNG exporter `LNG` (**`+140.24%`**, **Sharpe `0.95`**, Max DD `-24.9%`).

---

## 2. Physical Supply/Demand & Causal Weather Mechanics
- **EIA Regional Storage Alpha (`N = 205` Thursday `10:30 NY` releases):**
  - National `Lower_48` surplus vs 5Y avg explains structural price levels (`r = -0.681, Spearman ρ = -0.743, p = 0.0`), NOT single-week flow surprises (`1h r = 0.084, p = 0.40`). Release hour (`10:00–11:00 NY`) is strictly a liquidity/volatility event (`+52%` range, `+59%` vol, `p = 0.0`).
  - **Best Forward Return Signal:** **`South Central (r33)`** 4-week tightening (`tightening_4w_pct`) is the strongest leading predictor of 20-day forward `NG=F` returns (**`r = +0.218, p = 0.0019`**, `ρ = +0.214`), beating `Lower_48` (`r = +0.187, p = 0.0078`) and crushing `East` (`r = +0.055`) & `Midwest` (`r = +0.086`), because South Central houses salt caverns, Henry Hub, and Gulf LNG export terminals.
- **"Buy the Freeze, Sell the Thaw" (Wellhead Freeze-Offs):**
  - When Permian (`Midland TX T_min <= -4°C`) or Appalachia (`Pittsburgh PA T_min <= -12°C`) freezes (`n=36` winter days vs `355` normal), annualized vol explodes to **`210.8%`** (vs `73.7%`) and `>+5%` daily spike odds double (`27.78%` vs `13.24%`; Permian day avg `+1.841%`).
  - **Reversal Trap:** Forward 3-day returns **after** freeze-off days average **`-3.83%`** (and **`-5.30%`** after Permian freezes) as weather models warm back up.
- **Same-Day Weather Model Efficiency (`previous-runs-api`, `2025–2026`):**
  - Causal 3-day cumulative HDD forecast revisions reprice `NG=F` **on the same day** (`winter_3d_rev_same_day` `n=182, r = +0.164, p = 0.0272`), whereas trading 1 day late at close captures noise (`p = 0.7072`). Always check **`ECMWF` vs `GFS` 14-day HDD spread** rather than yesterday's realized temperature.

---

## 3. Positioning (`CFTC COT`), Intraday & Valuation Guardrails
- **CFTC COT Contrarian Trap (`2020–2026`, `361` weeks):**
  - **Never** blindly buy `NG=F` just because Managed Money is crowded net short (`mm_z_104w <= -1.25`). During winter (`Nov–Feb`, `n=21`), crowded shorts averaged **`-5.97%` (`20d`) and `-19.79%` (`40d`)** (`23.8%` positive) as CTAs pressed mild-winter gluts.
  - **However**, crowded shorts carry **`+18.69%` average 20d max upside excursions** — violent short-covering rips inside downtrends triggered by sudden cold model flips.
- **Intraday & Weekend Risk (`ng_1h_2025_2026.csv`):**
  - Crude oil's `Kalman-Divergent Fade` **fails** on `NG=F` (`-15.36%` net) as does `09:00 NY` ORB (`-28.75%`).
  - **Sunday `18:00 NY` Gap Risk (`92` weekends):** Winter weekend gaps average **`4.06%`** (`max 33.42%`!) with 50/50 Monday follow-through (`p = 0.95`). Never leave unhedged tight stops over winter weekends.
- **Cross-Asset Ratio (`CL/NG`):** At extreme cheap gas (`CL/NG >= 35x`, `n=143`), `NG=F` 60-day forward returns averaged **`+28.02%` (`88.8%` positive)**; near median `~21–24x`, valuation is neutral. `TTF=F` (`EUR/MWh * EURUSD / 3.41214`) exhibits low daily correlation (`r = 0.149`) and no 1-day lead-lag over Henry Hub.
