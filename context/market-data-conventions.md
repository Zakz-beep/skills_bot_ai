# Market Data & Provider Conventions

## 1. Hyperliquid (`hyperliquid_cli.py`)
- **Endpoint**: Public `POST https://api.hyperliquid.xyz/info` (no API key required).
- **Coins**:
  - Native perps use uppercase ticker: `BTC`, `ETH`, `SOL`, `HYPE`.
  - HIP-3 builder-deployed perps use prefix: `xyz:TSLA`, `xyz:NVDA`, etc. Do not strip the `xyz:` prefix.
  - Spot pairs use `@<index>` or canonical spot name (e.g. `PURR/USDC`).
- **Timestamps**: Hyperliquid `t` / `T` are Unix milliseconds (UTC).
- **Funding**: Hyperliquid settles funding **hourly**. Annualized APR = `hourly_rate * 24 * 365 * 100` (%).

## 2. Alpaca Options (`alpaca_options_cli.py`)
- **Feed**: Default `indicative` (delayed/modified quotes, not executable OPRA). Always check `provenance.feed`.
- **Index Proxies**: `SPX` → `SPY` (×10), `NDX`/`NDQ` → `QQQ` (×40), `VIX` → `VIXY` (×1).
- **DTE**: Calendar days from NY date (`America/New_York`). Same-day 0DTE contracts at/after 16:00 NY are excluded.

## 3. Yahoo / Equities OHLCV (`yfinance_cli.py`, `macro_cli.py`)
- **Intervals**: `1m, 5m, 15m, 1h, 1d, 1wk`.
- **Realized Volatility**: Log-return sample standard deviation annualized by `sqrt(252)` for daily bars (or `sqrt(365)` for 24/7 crypto).
- **Missing Sessions**: Never forward-fill or bridge missing market sessions across holidays/weekends.
