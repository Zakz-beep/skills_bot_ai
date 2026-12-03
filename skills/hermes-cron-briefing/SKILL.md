---
name: hermes-cron-briefing
description: Scheduled Hermes cron job workflows for Telegram market briefings (Macro + Kalman/ORB + Hyperliquid + Alpaca Options) using a single-shot aggregator CLI.
---

# Hermes Cron Job Briefing Skill

Use Hermes's built-in `cronjob` tool (`schedule_cronjob`, `list_cronjobs`, `remove_cronjob`) paired with `tools/cron_briefing_cli.py` so scheduled Telegram briefings run in **one** tool call.

## Aggregator Command (Used Inside Cron Prompts)

```bash
~/skills_bot_ai/.venv/bin/python ~/skills_bot_ai/tools/cron_briefing_cli.py --options-symbol SPY --orb-symbols SPY,BTC --hl-top 5
```
Add `--no-options` if Alpaca keys are not configured.

## Recommended Cron Schedules (WIB / UTC+7)
- **US Market Open Briefing (20:35 WIB Mon-Fri)**: `35 20 * * 1-5`
  - Prompt: *"Run cron_briefing_cli.py for SPY and BTC, then send a concise, mobile-clean Telegram summary (no tables, bold key levels, highlight GEX flip, Kalman/ORB state, and VIX)."*
- **Crypto 4h Funding & ORB Pulse**: `0 */4 * * *`
  - Prompt: *"Run cron_briefing_cli.py --no-options --orb-symbols BTC,ETH,SOL and flag any extreme funding APR (>30% or <-15%) or ORB breakouts."*
- **US Close Recap (04:05 WIB Tue-Sat)**: `5 4 * * 2-6`

## Guardrails
- Always deliver to `TELEGRAM_HOME_CHANNEL` (or current Telegram chat).
- Follow Telegram clean-formatting rules: no pipe tables, no `#` headers, no LaTeX, keep under 1,800 chars.
