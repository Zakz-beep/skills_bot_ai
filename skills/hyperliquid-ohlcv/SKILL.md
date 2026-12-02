---
name: hyperliquid-ohlcv
description: Read-only Hyperliquid perp/spot OHLCV candles, funding rates (hourly & APR), open interest, 24h volume, and L2 orderbook via public Info API. Supports native perps (BTC, ETH, SOL) and HIP-3 (xyz:TSLA).
---

# Hyperliquid OHLCV & Market Data Skill

Public, zero-API-key, read-only Hyperliquid Info API CLI (`tools/hyperliquid_cli.py`).

## Quick Commands (Hermes Terminal)

```powershell
# 1. OHLCV candles + realized volatility summary
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\hyperliquid_cli.py" candles BTC --interval 1h --limit 100 --tail 12

# 2. Top markets (mark price, 24h %, funding APR, OI, 24h volume)
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\hyperliquid_cli.py" markets --top 20 --sort volume

# 3. Funding rate history & annualized APR
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\hyperliquid_cli.py" funding BTC --limit 24

# 4. L2 Orderbook snapshot (spread bps + depth imbalance)
& "d:\Pribadi project\Hydra_Project\python\.venv\Scripts\python.exe" "d:\Pribadi project\alpaca-options-quant\tools\hyperliquid_cli.py" book BTC --depth 8
```

## Conventions & Guardrails
- **HIP-3 tickers**: Keep canonical prefix (e.g. `xyz:TSLA`, not `TSLAUSDT.P`).
- **Funding**: Settled hourly; `funding_apr_pct = rate * 24 * 365 * 100`.
- **Read-only**: Never place orders or infer aggressor trade flow from OHLCV candles.
