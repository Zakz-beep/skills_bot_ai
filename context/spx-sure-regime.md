# AI Agent Context — SPX Unified Regime Engine (`SURE`)

This document summarizes the Equitas (`SPX + VIX + US10Y + US Macro`, `2022-05-16` to `2026-12-03`) regime optimization, reinforcement learning audit, unified system design, and forensic validation underlying `tools/spx_regime_cli.py` and `skills/spx-sure-regime/SKILL.md`.

## 1. Benchmark Foundations (Strict OOS `2025–2026`, `N = 482` Days)
Tuning was strictly confined to `Inner Train 2022–2023 -> Inner Val 2024`, refit on `2022–2024` (`N = 659`; `VIX` subset `N = 471` from `2023-02-14`), and tested strictly OOS on `2025-01-01 .. 2026-12-03`.
- **Risk & Volatility Precision Winner:** `HAR-RV + VIX` (**`85.3`** composite | OOS $R^2 = 0.439$, QLIKE $= 0.4143$), followed by `HAR-RV` (`80.4`, $R^2 = 0.406$).
- **Tail-Shock Classifier Winner:** `Optimal HMM (K=3, diag, EMA5, spx_only)` (**#1 Tail ROC-AUC = `0.805`**, `79.3` composite #3 overall). Adding monthly US macro series or `US10Y` inside HMM emissions hurt transition stability (`spx_only` beat `spx_rates_macro`).
- **Label Persistence Winner:** `Optimal HSMM (K=4, poisson_long mu=19, EMA3)` cut switch rate to `6.2%/day` (`12.0d` median episode, `3.40x/yr` turnover), though 1 of 4 states remained unused in OOS.
- **VIX-HMM Data Caveat:** Local `VIX_indices_30m` has `0` rows in `2022` (starts `2023-02-14`), causing `HMM (+VIX/VRP)` to miss the `2022` bear market in training (`0.00` OOS Sharpe). Always verify `VIX` coverage when backtesting across `2022`.
- **Regime Allocator Winner:** `BOCPD / OCPD (Student-t, lam=20, kap=1.0, alp=2.0)` returned **`+25.56%`** (Sharpe **`0.85`**, Max DD **`-15.80%`**, `19.17x/yr` turnover vs `SPX B&H +24.34%` / Sharpe `0.75` / Max DD `-18.90%`) and scored highest step-model $R^2$ (`0.319`).
- **RL Contrast:** Discrete 12-state **`RL: Tabular Q-Learning (gamma=0.5, risk_lambda=2.0)`** led OOS allocation (**Sharpe `1.07`**, Max DD **`-11.36%`**, `Calmar 0.95` at `2 bps`) by avoiding `RateSurge` (`us10y_chg_20d > +25 bp`) and saturated `LowVol+Trend+` (`S02`), whereas continuous **`Recurrent RL`** severely overfit (`Val 2.02 -> OOS Sharpe 0.35, -23.09% DD`).

## 2. Why `SURE` Decouples Labels from Core-Satellite Allocation
Testing a naive multiplicative stack (`HAR-RV+VIX × HMM m_hmm + BOCPD`) in `2026` revealed **double-deleveraging** (`+1.44%` Symmetric / `-0.08%` Directional vs `BOCPD +7.73%`), because brief `1–6` day HMM spikes throttled rebounds while `125%` Calm sizing amplified pullbacks.

`SURE` fixes this with three decoupled modules:
1. **Module 1 (`R0..R4` Priority Labels):** `R4 CRISIS_STRESS` (`hmm==2`) -> `R3 RATE_SHOCK` (`us10y_chg_20d > 0.25`) -> `R2 BREAK_WATCH` (`bocpd_cp5d > 0.30`, `UP`/`COOLING`) -> `R1 TRANSITIONAL` (`hmm==1`) -> `R0 CALM_EXPANSION`.
2. **Module 2 (Volatility & Break Gauge):** `HAR-RV (+VIX)` forecast + `VRP` + `BOCPD cp5d`.
3. **Module 3 (`Core-Satellite 70/30`):** `0.70 * w_bocpd + 0.30 * w_rl_5seed` (averaging `seeds 0..4`).

## 3. Full-Cycle Walk-Forward (`2022-08-11` – `2026-12-03`, `N = 1,081` OOS Days)
Quarterly expanding refits every `63` bars (`18` refits; `HAR-RV` ran VIX-free until `2023-08-14`, then switched to `HAR-RV+VIX`):
- **`SURE-CoreSat-70/30 (5-Seed WF)` @ `2 bps`:** **`+71.24%`** (`13.36%` CAGR), Sharpe **`1.04`**, Max DD **`-13.75%`**, Calmar **`0.97`**, Turnover **`34.90x/yr`** (vs `SPX B&H`: `+73.28%`, `13.67%` CAGR, Sharpe `0.87`, Max DD `-18.90%`).
- **At `10 bps` Stress:** `SURE-CoreSat-70/30 (5-Seed WF)` stays Sharpe **`0.82`** (`+51.93%`, Max DD `-14.51%`), vs `RL 5-Seed` standalone collapsing to Sharpe **`0.50`** (`+19.86%`).
- **Top 5 Drawdowns Protected (`2 bps`):** Feb–Apr 2025 (`-18.90% -> -13.62%`), Aug–Oct 2022 (`-16.94% -> -11.87%`), Oct–Nov 2026 (`-11.62% -> -7.25%`), Jul–Oct 2023 (`-10.28% -> -6.49%`), Jan–Mar 2026 (`-9.10% -> -7.75%`).

## 4. Forensic Audit Summary (Honest Findings for Agents)
- **Not Pipeline Lookahead:** `Purged Refit` (`-1d` boundary gap) improved slightly (`Sharpe 1.07`); under `1-Day Execution Delay (t+2)`, `BOCPD` held `0.89` and `SURE-70/30` held **`0.92`** (`+58.76%`), whereas pure `RL 5-Seed` dropped from `1.26 -> 0.70`. Combined `Purged + Lagged 10Y + Delay t+2` gave `Sharpe 0.86` / `DD -14.79%` at `2 bps`.
- **Not Parameter-Overfit:** All **`13 / 13`** neighbor hyperparameter perturbations (`boc_lam`, `cp_thresh`, `us10y_thresh`, `rl_lam`, `rl_gamma`, `step`) and all `11/11` blend ratios (`0%–100%`) beat `SPX` on Sharpe (`0.98–1.12`) and Max DD (`-11.44%` to `-16.64%`).
- **Timing Skill vs Statistical Power:** Same-exposure 5d-block weight permutations (`n = 2,000`) confirm real timing (`Sharpe p = 0.0250`, `Max DD p = 0.0345`), and block-bootstrap `ΔMaxDD` vs SPX is significant (`p = 0.0442` full, `p = 0.0494` untouched `2025–2026`). However, `ΔSharpe` vs SPX (`p = 0.1012` bootstrap / `p = 0.0977` Ledoit-Wolf HAC) is borderline over `4.3` years and `DSR` drops below `95%` under strict `N=25–50` null dispersion (`56.2%`).
