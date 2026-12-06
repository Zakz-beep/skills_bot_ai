---
name: spx-sure-regime
description: SPX Unified Regime Engine (SURE) for S&P 500 market regime labeling (R0..R4), causal volatility/break forecasting (HAR-RV+VIX & Student-t BOCPD), and Core-Satellite allocation (70% BOCPD + 30% 5-Seed Tabular Q-Learning) via tools/spx_regime_cli.py.
---

# SPX Unified Regime Engine (`SURE`) Skill

Uses `tools/spx_regime_cli.py` (100% read-only, pure NumPy/SciPy + `oil_hmm_cli.GaussianHMM` + closed-form Ridge + online Student-t BOCPD + 5-seed Tabular Q-Learning, zero external ML dependencies).

## Quick Commands (Hermes VPS Terminal)

```bash
# 1. Live S&P 500 regime status, probabilities & SURE target exposure (Yahoo Finance ^GSPC, ^VIX, ^TNX)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/spx_regime_cli.py regime --source live --range 5y --tail 5 --format compact

# 2. Local 30m Equitas parquet mode (requires Data_market/Equitas/*.parquet + pyarrow)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/spx_regime_cli.py regime --source local --format compact

# 3. Zero-lookahead expanding walk-forward backtest (supports --tc-bps, --purge, --lag-us10y, --exec-delay)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/spx_regime_cli.py backtest --source live --range 5y --tc-bps 2.0 --format compact

# 4. Inspect latest 12-state 5-seed Tabular Q-Learning consensus policy
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/spx_regime_cli.py policy --source live --range 5y --format compact
```

## Unified 5-Regime Taxonomy (`R0..R4`, Strictly Causal Priority Order)
| Priority | Code & Label | Rule at Close `t` | Empirical Interpretation |
|---:|---|---|---|
| 1 | `R4: CRISIS_STRESS` | `hmm_state == 2` | Highest tail-shock density (`24%–33%` next-day `\|SPX\| > 1.5%`); elevated `RV` & `VIX`. |
| 2 | `R3: RATE_SHOCK` | Not `R4` and `us10y_chg_20d > +0.25` (`+25 bp`) | Bond-yield surge macro headwind (`-8.7%/yr` avg SPX drift in `2022–2026`). |
| 3 | `R2: BREAK_WATCH` | Not `R4/R3` and `bocpd_cp5d > 0.30` | Early online volatility/regime break; inspect `break_direction` (`UP` vs `COOLING`). |
| 4 | `R1: TRANSITIONAL` | Not `R4/R3/R2` and `hmm_state == 1` | Post-shock normalization / recovery phase (`+45%/yr` avg rebound drift in `2022–2026`). |
| 5 | `R0: CALM_EXPANSION` | Remaining bars (`hmm_state == 0`, calm rates) | Quiet low-vol expansion (`RV ~7%`). |

## Guardrails & Forensic Reality Checks
- **Never Double-Deleverage**: Do **not** multiply HMM state multipliers (`0.75 / 0.35`) directly on top of `HAR-RV+VIX` vol scaling — in 2026 OOS tests that caused whipsaws (`+1.44%` vs `SPX +6.39%` and `BOCPD +7.73%`). Keep `Module 1` (labeling), `Module 2` (vol gauge), and `Module 3` (`0.70 * BOCPD + 0.30 * RL_5Seed`) decoupled.
- **Execution Friction Sensitivity (`<= 5–6 bps` threshold)**: The `RL 5-Seed` satellite (`~87x/yr` turnover standalone) loses net alpha above `~6 bps` one-way cost. When trading above `6–10 bps`, weight toward `SURE-CoreSat-70/30` (remains Sharpe `0.82` at `10 bps`) or `100% BOCPD` (`16x/yr` turnover, Sharpe `0.81` at `10 bps`).
- **Close-Timing Assumption**: `RL Q-Learning` assumes same-day close rebalancing (`exec_delay` lowers standalone RL Sharpe `1.26 -> 0.70`, while `BOCPD` stays flat at `0.89` and `SURE-70/30` holds `0.92`).
- **Statistical Honesty**: `SURE-CoreSat-70/30` passed same-exposure permutation timing (`p = 0.0250`) and block-bootstrap drawdown reduction (`p = 0.0442`), with `13/13` parameter neighbors beating SPX; however, `ΔSharpe` (`+0.17` over SPX `4.3y`) is borderline (`p ≈ 0.10`), and `DSR` drops under heavy multiple-testing penalties (`N=25–50`). Treat `SURE` as a **robust risk & drawdown engine**, not a guaranteed bull-market outperformance guarantee (`2024` low-vol grind lagged SPX).
- **Provenance Field**: Check `provenance.rv_method` — `--source live` uses daily Parkinson range RV (`parkinson_daily_range_proxy`), whereas `--source local` computes exact 30-minute intraday realized variance (`realized_30m_intraday_sum_sq`).
