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

# 1b. Include causal EIA Crude Inventories (Actual, Forecast, 4-week EMA surprise & actual trend)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/oil_hmm_cli.py regime --instrument joint --interval 1d --range 2y --with-eia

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
