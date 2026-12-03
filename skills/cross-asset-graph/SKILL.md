---
name: cross-asset-graph
description: Maps linear (Pearson, OLS beta) and non-linear (Spearman, Distance Correlation dCor, lower-tail coupling, vol spillover) relationships and 20d vs 90d regime shifts across SPY, QQQ, VIX, TLT, GLD, DXY, WTI, and BTC.
---

# Cross-Asset Linear & Non-Linear Knowledge Graph Skill

Read `context/cross-asset-knowledge-graph.md` for structural asset roles before synthesizing daily reports.

## Quick Command

```bash
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/cross_asset_graph_cli.py --short-window 20 --long-window 90 --min-strength 0.25
```

Custom universe & windows:
```bash
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/cross_asset_graph_cli.py --symbols SPY,QQQ,^VIX,TLT,GLD,NVDA,BTC-USD --short-window 15 --long-window 60
```

## How to Interpret
- **`regime_shifts`**: Pairs where 20d correlation flipped sign or shifted by `>= 0.35` vs 90d baseline (e.g., `SPY<->TLT` turning positive signals an inflation/rate shock).
- **`hidden_nonlinear_links`**: High `distance_corr` (`>= 0.35`) despite weak `pearson_short` — detects non-linear coupling or vol clustering missed by linear correlation.
- **`tail_down_prob`**: Probability both assets drop into their bottom 15% together (crash coupling).
