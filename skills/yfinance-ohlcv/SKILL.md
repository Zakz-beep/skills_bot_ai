---
name: yfinance-ohlcv
description: Token-efficient Yahoo Finance OHLCV bars, 20d/60d annualized realized volatility, drawdown, and multi-ticker quotes for US stocks, ETFs, indices, FX, and crypto.
---

# Yahoo Finance OHLCV & Realized Vol Skill

Fast, zero-yfinance-dependency CLI (`tools/yfinance_cli.py`) using Yahoo Chart v8 JSON.

## Quick Commands (Hermes Terminal)

```powershell
# 1. OHLCV bars + 20d/60d annualized realized volatility + drawdown
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\yfinance_cli.py" ohlcv SPY --range 3mo --interval 1d --tail 15

# 2. Fast multi-ticker quote snapshot
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\yfinance_cli.py" quote SPY,QQQ,NVDA,^VIX,BTC-USD
```

## Guardrails
- Compare `rv_20_ann_pct` / `rv_60_ann_pct` against Alpaca `atm_iv_pct` to evaluate Variance Risk Premium (VRP).
- Never forward-fill or fabricate missing market-holiday sessions.
