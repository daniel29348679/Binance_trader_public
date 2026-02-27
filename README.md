# Binance Trader (Public Version)

This repository is a sanitized public copy for portfolio/interview review.

## Security Notes

- Sensitive credentials have been removed.
- Runtime secrets are loaded from environment variables.
- Do not commit real credentials into source code.

## Required Environment Variables

- `BINANCE_API_KEY`
- `BINANCE_API_SECRET`
- `OPENAI_API_KEY` (only required when `LLM_BACKEND == "openai"`)
- `DISCORD_BOT_TOKEN`
- `DISCORD_CHANNEL_ID`

You can copy `.env.example` to `.env` locally and fill in your own values.

## Project Structure

- `src/`: Rust trading and execution logic
- `backtest/`: Python backtesting scripts
