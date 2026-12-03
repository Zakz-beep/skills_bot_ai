# Cross-Asset Knowledge Graph Context (Linear & Non-Linear)

Use this structural map together with `tools/cross_asset_graph_cli.py` to turn raw numbers into institutional-grade daily intelligence.

## 1. Core Asset Nodes & Structural Roles
- **SPY (S&P 500)**: Broad US equity risk benchmark.
- **QQQ (Nasdaq 100)**: Long-duration growth/tech equity; highly sensitive to real yields (`^TNX` / `TLT`).
- **^VIX (Implied Vol)**: Equity fear gauge. Normally strongly inverse to `SPY` (`r ≈ -0.70 to -0.85`) with strong non-linear lower-tail coupling (`dCor` high).
- **GEX (Gamma Exposure)**: Dealer hedging feedback loop.
  - Positive GEX → mean-reverting/suppressed realized vol (`VIX` dampened, ORB breakouts fade more often).
  - Negative GEX → trend-amplifying (`VIX` spikes accelerate, ORB breakouts extend further).
- **TLT (20Y+ US Treasuries) / ^TNX (10Y Yield)**:
  - **Growth-shock regime**: `SPY` down + `TLT` up (negative `SPY-TLT` correlation — bonds hedge equities).
  - **Inflation/Rate-shock regime**: `SPY` down + `TLT` down (positive `SPY-TLT` correlation — bonds stop hedging!).
- **GLD (Gold)**: Real-rate & monetary/geopolitical hedge; typically inverse to `DXY` (`DX-Y.NYB`) and real yields.
- **DX-Y.NYB (DXY)**: Global dollar liquidity tightening/easing gauge. Rising `DXY` pressures `GLD`, `BTC-USD`, and multinational `QQQ` earnings.
- **BTC-USD / Hyperliquid**: High-beta liquidity & risk-appetite proxy; sensitive to `DXY` and `QQQ` in risk-on/risk-off regimes.

## 2. Linear vs. Non-Linear Signals
- **Pearson `r` (Linear)**: Measures average co-movement. Fails when relationships are U-shaped, asymmetric, or regime-dependent.
- **Spearman `rho` (Monotonic Non-Linear)**: Captures rank-order coupling even with fat tails/outliers.
- **Distance Correlation `dCor` (General Non-Linear)**: `0` iff independent. When `dCor` is high (`> 0.45`) while `|Pearson r|` is low (`< 0.25`), there is a **hidden non-linear link** (e.g., volatility clustering or asymmetric crash coupling).
- **Lower-Tail Coupling (`tail_dep_down`)**: Probability both assets drop into their bottom 15% simultaneously. High tail coupling means diversification fails during selloffs.
- **Volatility Spillover (`vol_spillover_r`)**: Correlation of `|returns|` — detects when turbulence in Bonds (`TLT`) or `DXY` is spilling into `SPY`/`QQQ`.

## 3. Daily Report Synthesis Checklist
1. **Regime State**: Macro (`VIX`, `10Y-3M` curve) + `GEX` regime + `Kalman/ORB` state.
2. **Graph Shifts**: Highlight any `regime_shift: true` edge (20d vs 90d correlation flip) or `nonlinear_dominant` edge.
3. **Cross-Check**: Does `IV` (Alpaca `atm_iv_pct` / `VIX`) match `RV` (`yfinance_cli` 20d/60d)? Does `QQQ/SPY` leadership match `TLT` direction?
4. **Experimentation**: If a pattern looks unusual, use `tools/param_lab_cli.py` to test custom Kalman/ORB or vol-surface parameters before concluding.
