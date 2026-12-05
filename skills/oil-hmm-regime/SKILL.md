---
name: oil-hmm-regime
description: Specialized Multivariate Gaussian Hidden Markov Model (HMM) for WTI (CL=F) and Brent (BZ=F) crude oil regime detection, causal forward-filtered state probabilities, transition persistence, and hyperparameter optimization.
---

# WTI & Brent Specialized HMM Regime Skill

Uses `tools/oil_hmm_cli.py` (pure NumPy/SciPy Rabiner-scaled Baum–Welch EM + causal forward filter, zero external ML dependencies).

## Quick Commands (Hermes VPS Terminal)

```bash
# 1. Live Joint WTI + Brent regime snapshot (causal state probs, next-bar forecast, transition matrix)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py regime --instrument joint --interval 1d --range 2y

# 2. Instrument-specific HMM (WTI-only or Brent-only, daily or 1h intraday)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py regime --instrument wti --interval 1d
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py regime --instrument brent --interval 1d
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py regime --instrument joint --interval 1h --range 3mo

# 3. Walk-forward causal regime evaluation (no look-ahead)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py backtest --instrument joint --interval 1d --range 4y

# 4. Re-optimize HMM hyperparameters (n_states, cov_type, features, stickiness) on latest Train/OOS split
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py optimize --instrument joint --interval 1d --range 4y
```

## Guardrails & Interpretation
- **Strictly Causal Probabilities**: Always read `current.causal_state_probs` ($P(S_t \mid x_{1:t})$) and `current.next_bar_forecast_probs` ($P(S_{t+1} \mid x_{1:t})$). Never use smoothed/Viterbi states for backtesting trade entries.
- **Canonical State Ordering**: States are sorted deterministically by ascending volatility (`State 0` = lowest-vol/calm carry, `State K-1` = highest-vol supply/macro shock).
- **Physical Spread Context**: Check `current.spread_zscore_20` alongside the HMM state — `WTI - Brent` mean-reversion is safer in low/normal-vol states and prone to blowouts in high-vol shock states.
- **Macro Classifier vs Continuous Vol Sizing**: 1d HMM is a **macro regime classifier** (`~3.4` switches/mo in 2026), NOT a substitute for continuous volatility predictors (`HAR-RV`, `GARCH(1,1)`, or `Ridge`, which score OOS `R² 0.41–0.49` vs discrete 4-state `R² 0.25`). See [`context/oil-cl-ho-microstructure-and-hmm.md`](../../context/oil-cl-ho-microstructure-and-hmm.md).
- **Sub-1D Switching Semantics**: Running HMM on `4h` (`35.5` switches/mo) or `1h` (`46.3` switches/mo) captures **intraday session volatility cycles** (Asia/London/NY), NOT multi-day macro regimes. Keep `1d` as the primary macro compass.
- **Crack-Spread Disambiguation (`CL + HO`)**: When refined distillate margins (`HO × 42 - CL`) are tight (`State 3`, `crack_z20 +1.49`), high-volatility states can represent **bullish supply/crack squeezes (`+30.2 bps/day`)**, whereas low-vol `State 0` with collapsing cracks (`crack_z20 -1.01`) signals defensive demand weakness (`-8.0 bps/day`).
