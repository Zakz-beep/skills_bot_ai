# Quantitative Formulas & Epistemic Guardrails

## 1. GEX (Gamma Exposure)
- **Formula**: `GEX_usd_1pct = sign * gamma * OI * 100 * S^2 * 0.01 = sign * gamma * OI * S^2`
  where `sign = +1` for calls, `-1` for puts.
- **Guardrail**: Model convention only, **not** observed dealer inventory. `max_pain` is only defined for a single expiry (`null` for multi-expiry).

## 2. IV Skew & 3D Term Surface
- Uses OTM convention: puts for `K < F`, calls for `K >= F`, where `F = S * exp(r * T)`.
- `rr_25d = IV(25Δ Put) - IV(25Δ Call)` (positive = downside put skew).
- `bf_25d = 0.5 * (IV(25Δ Put) + IV(25Δ Call)) - IV(ATM)`.
- Calendar arbitrage check flags any `w(T_{i+1}, k) < w(T_i, k) - 1e-4` where `w = IV^2 * T`.

## 3. eSSVI (Extended SSVI)
- Total variance: `w(k, theta) = (theta / 2) * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + 1 - rho^2))` with `phi(theta) = eta * theta^(-gamma)`.
- Enforces monotonic `theta_t` (no calendar arbitrage) and `eta * (1 + |rho|) <= 2` (no butterfly arbitrage).

## 4. Heston Stochastic Volatility
- 5 parameters: `(v0, kappa, theta, xi, rho)` priced via Albrecher little-trap + Lewis (2001) 64-pt Gauss-Legendre quadrature.
- **Feller Condition**: `2 * kappa * theta > xi^2`. Report `feller_satisfied` and `rmse_iv_bps`.

## 5. SQLite Read-Only Rules (`db_cli.py`)
- Always open with `uri=True` and `?mode=ro`.
- Only `SELECT`, `WITH`, `PRAGMA`, and `EXPLAIN` statements are permitted.
