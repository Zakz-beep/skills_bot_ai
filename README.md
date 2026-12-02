# Alpaca Options Quant (AI Agent Toolkit)

Token-efficient quantitative options analytics for AI agents (Hermes, Claude, Codex, Antigravity) powered by Alpaca Options data and pure **NumPy + SciPy** (no QuantLib or external MCP SDK required).

## Features
- **GEX**: Call-positive/put-negative BSM Gamma Exposure (USD per 1% spot move), Call/Put walls, Gamma Flip, Max Pain, and regime.
- **IV Skew**: ATM IV, 25Δ/10Δ Risk Reversal & Butterfly, ATM slope/curvature, and compact 11-point curve.
- **3D Term Surface**: Standardized `expiry × log-moneyness` IV matrix, ATM term structure (`contango`/`backwardation`), and calendar arbitrage check.
- **eSSVI**: Gatheral-Jacquier arbitrage-free surface calibration (`rho`, `eta`, `gamma`, `theta_t`) with guaranteed calendar & butterfly arbitrage freedom.
- **Heston**: Vectorized 5-parameter Heston stochastic volatility calibration (`v0`, `kappa`, `theta`, `xi`, `rho`) via Albrecher little-trap + Lewis (2001) quadrature, Feller check, and optional Heston vs BSM GEX comparison.
- **Single-Fetch Cache**: `analyze` runs all 5 models from one Alpaca snapshot fetch and outputs compact JSON.

## Setup

```bash
cp .env.example .env
# Fill in APCA_API_KEY_ID and APCA_API_SECRET_KEY in .env
pip install -e .
```

## CLI Usage

```bash
python alpaca_options_cli.py analyze SPY --min-dte 0 --max-dte 60
python alpaca_options_cli.py gex SPY --top 8
python alpaca_options_cli.py skew SPY --dte 30
python alpaca_options_cli.py surface SPY
python alpaca_options_cli.py essvi SPY --eval-k -0.1,0,0.1
python alpaca_options_cli.py heston SPY --min-dte 7 --max-dte 90 --with-gex
```

## MCP Server (Zero-Dependency Stdio)

```json
{
  "mcpServers": {
    "alpaca-options-quant": {
      "command": "python",
      "args": ["alpaca_options_mcp.py"]
    }
  }
}
```
