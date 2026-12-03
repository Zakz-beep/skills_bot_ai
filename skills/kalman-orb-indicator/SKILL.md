---
name: kalman-orb-indicator
description: 2-state Kalman Filter trend/z-score + Opening Range Breakout (ORB) levels & extension targets for US equities/ETFs (NY 09:30 open) and Hyperliquid crypto/HIP-3 perps (UTC 00:00 open).
---

# Kalman Filter + ORB Indicator Skill

Combines a 2-state `(level, slope)` Kalman Filter with session Opening Range Breakout (`orb_high`, `orb_low`, `orb_mid`, `±0.5x/±1.0x` targets) in one compact JSON call (`tools/kalman_orb_cli.py`).

## Quick Commands (Hermes Terminal)

```bash
# US Equity/ETF (NY 09:30 open, 15m ORB on 5m bars)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/kalman_orb_cli.py SPY --interval 5m --orb-minutes 15

# Hyperliquid Crypto / HIP-3 (UTC 00:00 open)
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/kalman_orb_cli.py BTC --interval 5m --orb-minutes 15
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/kalman_orb_cli.py xyz:TSLA --interval 15m --orb-minutes 30
```

## Interpretation
- **Kalman Z-Score (`kalman_zscore`)**: `> +2.0` = `overbought_stretch`, `< -2.0` = `oversold_stretch`.
- **Confluence**: `bullish_orb_with_kalman_trend` / `bearish_orb_with_kalman_trend` confirms breakout direction aligns with Kalman slope; `orb_kalman_divergence` warns of potential fakeout/mean-reversion.
- Descriptive technical state only — not automated trade signals.
