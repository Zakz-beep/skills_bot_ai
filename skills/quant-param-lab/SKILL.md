---
name: quant-param-lab
description: Free-parameter experimentation sandbox for AI agents ('coba-coba'). Lets the agent invent, sweep, and evaluate custom Kalman Filter parameters, Heston smiles, and eSSVI parameters.
---

# Quant Parameter Lab Skill (Free Experimentation)

Use `tools/param_lab_cli.py` whenever you want to test your own hypotheses or custom parameter combinations ("coba-coba").

## 1. Kalman Filter Custom / Grid Sweep

```bash
# Test custom parameter grid on SPY or BTC (causal walk-forward, no look-ahead)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/param_lab_cli.py kalman-test SPY --interval 1h --range 3mo --q-level 0.01,0.05,0.2 --q-slope 0.002,0.01 --r-obs 0.5,1.0 --z-entry 1.0,1.5,2.0 --hold-bars 3 --mode trend
```
Switch `--mode mean_reversion` to test contrarian fades when `|z| >= z_entry`.

## 2. Heston & eSSVI What-If Simulators

```bash
# Test custom Heston parameters & Feller condition
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/param_lab_cli.py whatif-heston --spot 595 --dte 30 --v0 0.035 --kappa 2.5 --theta 0.045 --xi 0.55 --rho -0.70

# Test custom eSSVI parameters & butterfly-arbitrage check
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/param_lab_cli.py whatif-essvi --rho -0.55 --eta 0.9 --gamma 0.25 --theta 0.004 --dte 30
```

## Guardrails
- Always report `trades`, `win_rate_pct`, `profit_factor`, and warn about small-sample or in-sample overfitting when presenting sweep results.
