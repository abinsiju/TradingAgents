# CLAUDE.md

Fork of [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) (Apache-2.0). Working branch:
`legacy-0.7.x` (Python). Read `docs/ARCHITECTURE.md` before changing code.

## Ground rules (apply to every session)

1. **License and credit.** Keep the original `LICENSE` and `NOTICE` files unmodified (upstream currently ships only
   `LICENSE`; if a `NOTICE` appears upstream, keep it too). The README must credit TauricResearch as the original
   authors (Apache-2.0). Do not remove upstream copyright headers or attribution.
2. **Paper trading only.** Never place live orders, never add code that connects to a live brokerage or exchange
   account, and never add live-trading credentials. Simulated or paper endpoints only.
3. **Secrets.** API keys live in `.env` (and `.env.enterprise`), never in code, docs, logs, commits or prompts.
   `.env` must stay in `.gitignore`; check this before any commit that touches ignore files or adds config.
4. **Models.** Use Claude through the Anthropic API (`llm_provider=anthropic`). Sonnet for reasoning and reviews,
   Haiku for routine checks. Do not default to other providers.
5. **Cost gate.** Before any run that makes many API calls (backtests, multi-ticker or multi-date sweeps, loops over
   `propagate`), estimate the cost (calls x tokens x model price) and **ask the user first**. A single
   `propagate()` is roughly 15-40+ LLM calls; a backtest is tickers x dates times that, plus one reflection per cell.

## Setup

- Python 3.13 venv in `.venv` (`uv venv --python 3.13 && uv pip install .`); activate with `source .venv/bin/activate`.
- Keys: copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY`.
- Config overrides go through `TRADINGAGENTS_*` env vars (see `.env.example`).

## Git

- `origin` = `abinsiju/TradingAgents` (fork), `upstream` = `TauricResearch/TradingAgents`.
- Leave upstream `main` (TypeScript v1.x) alone; do work on `legacy-0.7.x` or feature branches off it.
