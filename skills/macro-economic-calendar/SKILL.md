---
name: macro-economic-calendar
description: Cross-asset macro regime snapshot for AI agents (VIX vol regime, US 10Y vs 3M yield spread, DXY, SPY, TLT, GLD, WTI Crude, BTC-USD) in a single compact JSON call.
---

# Macro Regime Snapshot Skill

Single-call cross-asset macro regime CLI (`tools/macro_cli.py`).

## Quick Command (Hermes Terminal)

```powershell
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\macro_cli.py"
```

## Outputs & Guardrails
- `regime.vol_regime`: `low_vol` (`VIX < 15`), `normal` (`15 <= VIX < 22`), `elevated` (`VIX >= 22`).
- `regime.us_10y_3m_spread_pct` & `curve_state`: `inverted` when `^TNX - ^IRX < 0`.
- Descriptive market context only; not causal macro event forecasting.
