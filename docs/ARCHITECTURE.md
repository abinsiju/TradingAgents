# TradingAgents Architecture (Python, v0.7.x)

Scope: the Python multi-agent framework on branch `legacy-0.7.x` (tracks `upstream/0.7.x`, package version `0.7.1`,
commit `9fa1196`). This is **not** the TypeScript v1.0.x rewrite on `main`, which is a different product (a single
research agent, Tauric-hosted data, no trading decision).

Everything below was read from the source. `tradingagents/` is the library, `cli/` the terminal front end,
`main.py` a minimal programmatic example.

## 1. One-paragraph summary

A run takes `(ticker, trade_date)` and executes a [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph`.
Four analysts work in parallel and write reports. A Bull and a Bear researcher debate them, a Research Manager rules
on the debate, a Trader turns the ruling into a transaction proposal, three risk analysts debate the proposal, and a
Portfolio Manager issues the final 5-tier rating (Buy / Overweight / Hold / Underweight / Sell). The rating is
written to a markdown memory log; on later runs it is settled against real price outcomes and turned into a short
lesson that the Portfolio Manager reads. **The code never places an order** (see section 8).

## 2. Flow diagram

```mermaid
flowchart TD
    IN([ticker + trade_date]) --> START((START))

    subgraph PAR[Parallel fan-out: each analyst runs in its own subgraph]
        MA[Market Analyst<br/>tools: OHLCV, indicators, verified snapshot]
        SA[Sentiment Analyst<br/>no tools: pre-fetches news + StockTwits + Reddit]
        NA[News Analyst<br/>tools: news, global news, FRED macro, Polymarket]
        FA[Fundamentals Analyst<br/>tools: fundamentals, statements, insider tx]
        ML[Memory Log step<br/>settles past decisions, loads lessons]
    end

    START --> MA & SA & NA & FA & ML
    MA & SA & NA & FA & ML -->|join: wait for all| BULL

    subgraph DEBATE1[Research debate: count < 2 x max_debate_rounds]
        BULL[Bull Researcher] -->|route| BEAR[Bear Researcher]
        BEAR -->|route| BULL
    end

    BULL -->|count reached| RM
    BEAR -->|count reached| RM
    RM[Research Manager<br/>deep model, structured ResearchPlan] --> TR[Trader<br/>quick model, structured TraderProposal]

    subgraph DEBATE2[Risk debate: count < 3 x max_risk_discuss_rounds]
        AGG[Aggressive Analyst] --> CON[Conservative Analyst]
        CON --> NEU[Neutral Analyst]
        NEU --> AGG
    end

    TR --> AGG
    AGG -->|count reached| PM
    CON -->|count reached| PM
    NEU -->|count reached| PM
    PM[Portfolio Manager<br/>deep model, structured PortfolioDecision] --> END((END))
    END --> OUT([final_trade_decision + final_rating])
    OUT --> LOG[(memory log: pending entry)]
    LOG -.later run: price outcome + Reflector LLM call.-> ML
```

Source of truth for the wiring: `tradingagents/graph/setup.py` (edges), `graph/conditional_logic.py` (routing).

## 3. Agents

All agents are factory functions `create_*(llm)` returning a node `state -> partial state update`. Their shared
state is `AgentState` (`agents/state.py`), a `MessagesState` plus the fields below.

Every agent prompt includes the deterministic **instrument context** (company identity resolved once at run start via
yfinance, `agents/context.py`) so the model does not guess what the ticker is, and an optional output-language
instruction. Debaters and decision agents also see the optional **portfolio context** (holdings and cash).

### 3.1 Analysts (`agents/analysts/`)

| Agent | Role | Inputs (state) | Tools / data | Output (state key) |
|---|---|---|---|---|
| Market Analyst | Technical analysis; picks up to 8 indicators from a fixed menu (SMAs, EMA, MACD, RSI, Bollinger, ATR, VWMA) | `trade_date`, `company_of_interest`, `instrument_context` | `get_stock_data`, `get_indicators`, `get_verified_market_snapshot` | `market_report` |
| Sentiment Analyst | Social and headline sentiment | same | **None.** The node itself fetches Yahoo news, StockTwits and Reddit RSS before the LLM call and puts them in the prompt. Optional TypeSafe "Jev" screening of posts. Structured `SentimentReport` | `sentiment_report` |
| News Analyst | Company and macro news | same | `get_news`, `get_global_news`, `get_macro_indicators` (FRED), `get_prediction_markets` (Polymarket) | `news_report` |
| Fundamentals Analyst | Financials, profile, insider activity | same | `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, `get_income_statement`, `get_insider_transactions` | `fundamentals_report` |

Mechanics worth knowing:

- Each analyst is wrapped by `_analyst_graph()` in `graph/setup.py` as its own compiled subgraph (`agent` <-> `tools`
  `ToolNode`) with a **private message history**; it returns only its report key, so parallel analysts never write the
  same state key.
- `take_turn()` (`analysts/turn.py`) is one LLM turn with tools bound. After `max_tool_rounds` (default 20) tool
  rounds, a `wrap_up` node asks for the report with tools disabled, so a looping model cannot hit the recursion limit.
- Every tool takes `trade_date` via `InjectedState` and clamps requested dates to it (`dataflows/date_window.py`), so
  an analyst cannot read data from after the analysis date (look-ahead protection for backtests).
- Which analysts run is selectable: `selected_analysts` in `("market", "social", "news", "fundamentals")`
  (`graph/analyst_execution.py`). Note the Sentiment Analyst's key is `"social"`.

### 3.2 Researchers (`agents/researchers/`)

| Agent | Role | Inputs | Output |
|---|---|---|---|
| Bull Researcher | Argues for investing; rebuts the Bear | all 4 reports, debate history, last Bear argument | appends to `investment_debate_state` (`bull_history`, `history`, `current_response`, `count + 1`) |
| Bear Researcher | Argues against; rebuts the Bull | same, mirrored | same, `bear_history` |

Plain `llm.invoke(prompt)`, free text, quick model. They alternate until `count >= 2 * max_debate_rounds`
(default `max_debate_rounds=1`, so one Bull turn and one Bear turn).

### 3.3 Research Manager (`agents/managers/research_manager.py`)

Judge of the Bull/Bear debate. Input: `investment_debate_state.history`. Uses **structured output**
(`ResearchPlan`: recommendation on the 5-tier scale, rationale, strategic actions), rendered to markdown. Output:
`investment_plan`. **Deep model.** The prompt tells it to commit to the stronger side and not to Hold merely because
the debate conflicts.

### 3.4 Trader (`agents/trader/trader.py`)

Input: `investment_plan`, `market_report` (for price-grounded entry and stop levels), portfolio context. Structured
`TraderProposal`: action restricted to **Buy / Hold / Sell** (Overweight maps to Buy, Underweight to Sell), reasoning,
optional entry price, stop loss, position sizing (absolute prices, never percentages; bad values are coerced to
`None`). Output: `trader_investment_plan`. **Quick model.**

### 3.5 Risk analysts (`agents/risk_mgmt/`)

| Agent | Stance | Input | Output |
|---|---|---|---|
| Aggressive Analyst | Champions high-reward | `trader_investment_plan`, 4 reports, portfolio, other two analysts' last replies | appends to `risk_debate_state` |
| Conservative Analyst | Capital preservation | same | same |
| Neutral Analyst | Balanced | same | same |

Free text, quick model. They rotate Aggressive -> Conservative -> Neutral until
`count >= 3 * max_risk_discuss_rounds` (default one turn each).

### 3.6 Portfolio Manager (`agents/managers/portfolio_manager.py`)

Final decision-maker. Inputs: `investment_plan`, `trader_investment_plan`, `risk_debate_state.history`,
`past_context` (lessons from the memory log), portfolio context. Structured `PortfolioDecision` (rating, executive
summary, investment thesis). Outputs: `final_trade_decision` (markdown) and `final_rating`. **Deep model.** If
structured output is unsupported or fails, it falls back to free text and the rating is regex-parsed
(`agents/rating.py`); an unparseable rating becomes `REVIEW`, never a silent Hold.

### 3.7 Non-LLM-agent graph node: Memory Log

`TradingAgentsGraph._memory_step` runs in parallel with the analysts. It settles every ticker's due past decisions
(price fetch plus one Reflector LLM call each) and returns `past_context` for the Portfolio Manager. Failures are
caught and reported in `memory_note`; they do not end the run.

## 4. How information moves, and decision order

Agents never call each other. They communicate only through `AgentState` (a shared blackboard); LangGraph edges and
two routing functions decide who runs next.

Order of a decision:

1. `TradingAgentsGraph.propagate(ticker, date)` validates the date (`YYYY-MM-DD`, not in the future), resolves the
   instrument identity, and builds the initial state (`graph/propagation.py`).
2. **Parallel:** Market, Sentiment, News, Fundamentals analysts and the Memory Log step all start from `START`.
3. **Join:** `add_edge(first_steps, "Bull Researcher")` waits for all of them.
4. **Research debate:** Bull -> Bear -> ... until the turn cap (`should_continue_debate`).
5. **Research Manager** writes `investment_plan`.
6. **Trader** writes `trader_investment_plan`.
7. **Risk debate:** Aggressive -> Conservative -> Neutral -> ... until the turn cap (`should_continue_risk_analysis`).
8. **Portfolio Manager** writes `final_trade_decision` and `final_rating`.
9. `record_decision()` writes the state log JSON and a `pending` entry to the memory log.

State fields: `market_report`, `sentiment_report`, `news_report`, `fundamentals_report` -> `investment_debate_state`
-> `investment_plan` -> `trader_investment_plan` -> `risk_debate_state` -> `final_trade_decision`, `final_rating`.
Side inputs: `past_context`, `memory_note`, `portfolio_context`, `instrument_context`.

Persistence and resilience:

- **Checkpointing** (`graph/checkpointer.py`): optional per-ticker SQLite via LangGraph `SqliteSaver`; the thread id
  hashes ticker, date, analyst set, debate depth and the rest of the config, so a changed setup starts fresh.
- **Memory log** (`memory/log.py`): append-only markdown at `~/.tradingagents/memory/trading_memory.md`.
- **Settlement** (`memory/settlement.py`, `memory/reflection.py`): once `holding_period_days` (default 5) trading days
  have passed, raw return and alpha vs a regional benchmark (SPY for US, `^NSEI` for `.NS`, and so on via
  `benchmark_map`) are computed and the `Reflector` writes 2-4 sentences of lesson. Only the Portfolio Manager sees
  them.

## 5. Where LLM calls happen

Two model tiers, both built in `TradingAgentsGraph.__init__` via `create_tier_client`
(`llm_clients/factory.py`):

| Tier | Config keys | Used by |
|---|---|---|
| quick | `quick_think_llm` (+ optional `quick_think_provider`, `quick_think_backend_url`) | 4 analysts, Bull, Bear, Trader, 3 risk analysts, Reflector |
| deep | `deep_think_llm` (+ optional provider/backend_url) | Research Manager, Portfolio Manager |

Per single-ticker run, with defaults (1 debate round, 1 risk round):

| Step | LLM calls |
|---|---|
| Market, News, Fundamentals analysts | 2+ each (one per tool round, up to 20 rounds + wrap-up) |
| Sentiment analyst | 1 (data pre-fetched) |
| Bull + Bear | 2 |
| Research Manager | 1 (+1 if structured output fails) |
| Trader | 1 (+1 on fallback) |
| 3 risk analysts | 3 |
| Portfolio Manager | 1 (+1 on fallback) |
| Reflector | 1 per past decision settled this run |

Realistically 15-40+ calls per run, dominated by the tool-using analysts. A backtest multiplies that by
tickers x dates.

Other LLM-adjacent calls: the optional TypeSafe "Jev" post screening (`agents/post_screen.py`, HTTP POST to
TypeSafe, not a Claude/OpenAI call).

### Providers and models (`llm_clients/`)

`create_llm_client()` dispatches on `llm_provider`:

| Provider value | Client | Notes |
|---|---|---|
| `anthropic` | `AnthropicClient` (`langchain_anthropic.ChatAnthropic`) | `ANTHROPIC_API_KEY`; `effort` passed only to models that support it |
| `google` | `GoogleClient` | `GOOGLE_API_KEY`; `google_thinking_level` |
| `azure` | `AzureOpenAIClient` | `.env.enterprise` |
| `bedrock` | `BedrockClient` | optional extra `pip install ".[bedrock]"` |
| `openai`, `xai`, `deepseek`, `qwen`, `glm`, `minimax`, `openrouter`, `mistral`, `kimi`, `groq`, `nvidia`, `ollama`, `openai_compatible`, `chatgpt` (subscription login) | `OpenAIClient` (OpenAI-compatible, `llm_clients/openai_client.py`) | per-model quirks in `llm_clients/capabilities.py` |

Defaults in `default_config.py`: `llm_provider="openai"`, `deep_think_llm="gpt-6-sol"`,
`quick_think_llm="gpt-6-luna"`. Everything is overridable by `TRADINGAGENTS_*` env vars (`.env.example`).

Anthropic entries in the CLI model catalog (`llm_clients/model_catalog.py`): quick `claude-sonnet-5`,
`claude-haiku-4-5`; deep `claude-opus-5-5`, `claude-fable-5-1`, `claude-sonnet-5`. Any other ID can be entered as a
custom model; an ID missing from the catalog only logs a warning (`validators.py`).

Structured output uses each provider's native mode (tool-use for Anthropic). If it fails, the agents fall back to plain
`llm.invoke` (`agents/structured.py`).

## 6. Where market and news data comes from

Agents never call vendors directly. Tools in `agents/tools.py` call `route_to_vendor()` (`dataflows/router.py`), which
looks up the configured vendor chain per category in `default_config.py["data_vendors"]` (override per tool with
`tool_vendors`). Missing optional vendors degrade to a sentinel string instead of raising; core ones raise.

| Data | Default vendor | Alternatives | Key |
|---|---|---|---|
| OHLCV prices (`core_stock_apis`) | Yahoo Finance via `yfinance` | Alpha Vantage | none / `ALPHA_VANTAGE_API_KEY` |
| Technical indicators | `yfinance` data + `stockstats` | Alpha Vantage | same |
| Fundamentals and statements | SEC EDGAR XBRL (US filers, as filed), then `yfinance` | Alpha Vantage | `SEC_EDGAR_USER_AGENT` (a contact address) |
| Company and global news, insider transactions | `yfinance` news/search | Alpha Vantage | same |
| Macro series (CPI, rates, yields, VIX, ...) | FRED (`api.stlouisfed.org`) | none | `FRED_API_KEY` (free, optional) |
| Prediction markets | Polymarket Gamma API | none | none |
| Social sentiment | StockTwits public stream, Reddit RSS search | none | none (optional `TYPESAFE_API_KEY`) |
| Instrument identity | `yfinance` ticker info | none | none |
| Settlement closes and benchmark | `yfinance` (`get_closes`) | none | none |

Point-in-time safety: price, fundamentals and macro paths are clamped to `trade_date`. StockTwits and Reddit are not
archived, so a historical run's social inputs are **not** point-in-time (the code says so itself).

## 7. How the final decision is produced

1. The Bull/Bear debate is distilled by the Research Manager into a 5-tier `ResearchPlan`.
2. The Trader maps that to a Buy/Hold/Sell proposal with optional entry, stop and sizing.
3. The three risk analysts argue over the Trader's proposal.
4. The Portfolio Manager reads the research plan, the trader proposal, the risk debate and past lessons, and returns a
   `PortfolioDecision`. `rating` (Buy / Overweight / Hold / Underweight / Sell) becomes `final_rating`; the rendered
   markdown becomes `final_trade_decision`.
5. `propagate()` returns `(final_state, run_rating(final_state))`; the second value is the "signal"
   (the rating, or `REVIEW`).

There is no numeric scoring or voting. The decision is an LLM judgment over text, with typed output only for the
rating and a few fields.

## 8. What the code does not do: trade execution

A search of `tradingagents/` and `cli/` finds no broker, exchange or order-placement code and no execution dependency
in `pyproject.toml`. The upstream README says an approved proposal "will be sent to the simulated exchange", but no
such component exists in this version. `portfolio.py` is read-only input (holdings and cash supplied by the caller),
and `backtest.py` states that it is deliberately not a portfolio simulator: a rating has no quantity, fill price or
cash ledger. So there is nothing here that can place a live order; the paper-trading rule in `CLAUDE.md` constrains
any future code added to this fork.

## 9. Entry points

- CLI: `tradingagents` (`cli/main.py`, Typer). Default command is interactive analysis; flags include `--ticker`,
  `--date`, `--analysts`, `--checkpoint`, `--portfolio`, `--save/--show/--html`. Subcommand
  `backtest --start --end --every --analysts --run-id` sweeps tickers x dates. `login chatgpt` / `logout chatgpt`.
- Library: `main.py` shows `TradingAgentsGraph(debug=True, config=...).propagate("NVDA", "2026-09-01")`.
- `backtest.py`: `run_backtest()` runs `propagate` per (ticker, date) cell into its own memory log, then
  `settle_pending` per ticker; `summarize()` reports hit rate and mean alpha per rating.

Cost warning: a backtest is tickers x dates full pipelines plus one reflection each. Estimate before running
(see `CLAUDE.md`).

## 10. Planned changes vs what already exists

Status: **exists** (nothing to build), **partly** (a building block exists), **new**. None of this is implemented.
All plug-in points are in `graph/setup.py` unless stated; a new node needs a state key in `agents/state.py` and an
edge or conditional edge.

| Planned change | Status | What exists today | Where it plugs in |
|---|---|---|---|
| Devil's-advocate verifier | **Partly** | Bull/Bear debate and the three risk debaters argue against each other, but they argue opinions from the same reports. The Market Analyst is told to treat `get_verified_market_snapshot` as the source of truth, and the Trader is grounded in the market report. Nothing re-checks a report's factual claims against tool data after the fact. | New node between `Research Manager` and `Trader` (verify `investment_plan` against the four reports and fresh tool data), and optionally before `Portfolio Manager`. New state key (for example `verification_report`), read by Trader and PM. Needs tools bound to it, like an analyst subgraph (`_analyst_graph`). |
| Macro agent | **Partly** | The News Analyst already has `get_macro_indicators` (FRED, `FRED_API_KEY` needed), `get_global_news` and `get_prediction_markets`, so macro is a side duty of the news report. No dedicated macro report, no real-yield alias (a raw series ID such as `DFII10` works, because unknown names pass through as FRED IDs). | New entry in `ANALYST_NODE_SPECS` (`graph/analyst_execution.py`) plus a factory in `agents/analysts/`, a `macro_report` key in `AgentState` and `create_initial_state`, and a mention in the Bull, Bear, risk and Trader prompts, which name the four reports explicitly. Also `cli/models.py` (`AnalystType`), `reporting.py` and `report_html.py`. |
| Track-record weighting | **Partly** | The memory log stores each decision's rating and, once settled, raw return, alpha and holding window; the Reflector writes a lesson. Only the Portfolio Manager reads lessons, as free text. `backtest.summarize()` scores hit rate and mean alpha **per final rating**, not per agent. Analyst reports carry no structured stance, so per-agent attribution is not recorded. | Record each agent's stance at `record_decision()` (`graph/trading_graph.py`) into the log (`memory/log.py`); score it in `memory/settlement.py`; feed weights into the Research Manager and Portfolio Manager prompts or into plain-code aggregation. Needs structured stance output from analysts (they are free text today). |
| Leaderboard and benching | **New** | Analyst selection exists (`selected_analysts`), so benching an analyst is mechanically possible. Debaters, managers and Trader are fixed in the graph and cannot be benched without graph changes. No per-agent scoring anywhere. | A per-agent score table built from the weighting data above (`backtest.py` `summarize()` is the natural home), a rule that turns scores into a bench list, and `setup_graph(selected_analysts=...)` consuming it. Needs enough settled decisions per agent to mean anything. |
| Plain-code risk manager | **Implemented** (see section 12.1) | No deterministic risk code. Stop loss and sizing are LLM-written optional fields in `TraderProposal`; `portfolio.py` is text for prompts; ATR is available to the Market Analyst but nothing computes a stop from it. | New **non-LLM** node after `Portfolio Manager` (or between `Trader` and the risk debate) that takes the proposal plus portfolio and price data and applies hard limits: per-trade risk %, ATR-based stop, max position, exposure and drawdown caps, with veto or clip. It writes the approved or rejected proposal to state. |

**The LLM risk debaters do not replace a plain-code risk manager.** The Aggressive, Conservative and Neutral analysts
produce opinions as prose, they are told to argue a stance, they cannot be guaranteed to apply a limit, and the
Portfolio Manager can overrule them. A plain-code manager enforces numeric limits the same way every run, whatever
the models say. The debaters stay as input to the decision; the code is the gate before any proposal is used.

## 11. Data-layer check: gold, silver, Nasdaq

Probed on 2026-12-03 by calling the real tools (no LLM) for analysis dates 2026-11-20 and 2026-12-02. The probe
scripts are not committed.

| Instrument | Symbol handling | Prices, indicators, snapshot | News | Notes |
|---|---|---|---|---|
| Gold | `XAUUSD`, `XAU`, `GOLD` -> `GC=F` (alias table, `dataflows/symbols.py`); `GC=F` and `GLD` pass through | Work (15 rows for Nov 2026, RSI, verified snapshot) | `GLD` works; `GC=F` returned "unavailable" on both dates | `GC=F` is a continuous front-month future, so roll gaps are not marked |
| Silver | `XAGUSD`, `XAG`, `SILVER` -> `SI=F`; `SI=F` and `SLV` pass through | Work | `SLV` and `SI=F` work (`SI=F` on the recent date) | same continuous-contract caveat |
| Nasdaq | `NAS100`, `US100`, `USTEC` -> `^NDX`; `NQ=F`, `QQQ` pass through | Work for `NQ=F`, `QQQ`, `^NDX` | `QQQ`, `NQ=F` work on the recent date; both empty on the older date | `^NDX` is an index, not tradeable |

Works out of the box:
- Symbol aliases for all of these, with the benchmark for alpha defaulting to SPY.
- Daily OHLCV, all indicators in the Market Analyst menu, and the verified snapshot, through `yfinance`.
- Instrument identity resolves correctly: "SPDR Gold Shares" (ETF), "Gold Feb 27" (FUTURE), "Nasdaq 100 Dec 26" (FUTURE),
  "Invesco QQQ Trust" (ETF), "NASDAQ-100" (INDEX). The identity prompt is written for companies and crypto, so a
  future or index is described as a "company" unless the prompt is adapted.
- FRED macro: `dollar_index`, `10y_treasury`, `inflation_expectations` (breakeven), `vix`, `fed_funds_rate`. A raw
  series ID such as `DFII10` (10-year real yield) also works, but needs `FRED_API_KEY`.
- ETFs (`GLD`, `SLV`, `QQQ`) get SEC EDGAR/Yahoo statements where available; for GLD and SLV the balance sheet came
  from SEC EDGAR on the older date.

Missing or weak:
1. **News is not historical.** Yahoo news serves only recent items. Anything but a very recent date can come back
   "unavailable", and a futures ticker (`GC=F`, `NQ=F`) is hit and miss. ETF tickers returned news more reliably.
   This also limits backtests: the code says so itself.
2. **Fundamentals are empty for these instruments.** Gold, silver and index futures have no statements, and for
   historical dates the profile and insider tools are withheld by design (point-in-time guard). The Fundamentals
   Analyst gets nearly nothing for a metals or index run. Consider dropping it (`selected_analysts`) or replacing it.
3. **Sentiment.** StockTwits returned HTTP 404 for `GC=F`, and Reddit searches only `wallstreetbets`, `stocks`,
   `investing` for these tickers (no gold or silver communities). Recent-window StockTwits for `GLD` was not
   confirmed either way.
4. **No commodity-specific data.** No COT positioning, ETF holdings or flows, central-bank buying, real-yield alias,
   or Nasdaq earnings/breadth data. Macro drivers for gold (real yields, dollar) are reachable only through FRED.
5. **Contract specs.** Nothing knows contract multipliers, tick sizes, margin, session hours or roll dates.
6. **Benchmark.** Alpha for `GLD`, `SLV`, `GC=F`, `SI=F` is measured against SPY, which is a poor yardstick for
   metals. Set `TRADINGAGENTS_BENCHMARK_TICKER` (for example `GLD` for silver, or leave raw return).
7. **Indices.** `^NDX` has prices but no volume, so volume-based indicators (VWMA) are thin.

Recommendation: for a first run use the ETFs (`GLD`, `SLV`, `QQQ`). They have identity, prices, statements and news
with no extra work. Treat the futures as price-only until news and contract handling are added.

## 12. From a rating to an executable trade proposal

The pipeline ends in `final_rating` (5 tiers) and `final_trade_decision` (prose). The only trade-shaped output is the
Trader's `TraderProposal`, produced **before** the risk debate, and the Portfolio Manager neither revises nor
restates it.

| Needed | What exists | Gap |
|---|---|---|
| Direction | Trader action Buy / Hold / Sell (`TraderAction`); PM rating on 5 tiers | The two can disagree and nothing reconciles them. Sell does not say exit-long versus open-short. Hold does not say flat versus keep the position. No mapping from Overweight/Underweight to a size change. |
| Entry | `entry_price`, optional float | Can be omitted. No order type (market, limit, stop), no validity or time in force, no check against the latest price. |
| Stop loss | `stop_loss`, optional float | Can be omitted. Not validated to be on the correct side of entry, not tied to ATR or support, not checked for distance. |
| Take profit | **Done** (12.1): `take_profit` on `TradeProposal` | Reward-to-risk of at least 1.5 enforced by the risk manager. |
| Position size | `position_sizing`, free-text string | Needs a number: units or contracts, derived from account equity, risk per trade and stop distance. `portfolio.py` carries cash and holdings but not equity, margin, leverage or risk limits. |
| Final authority | PM decides the rating | The executable proposal must come from, or be checked against, the PM's decision, after the risk debate. Today it is the opposite order. |
| Risk gate | **Done** (12.1) | Plain-code risk manager rules on every proposal. |
| Instrument rules | none | Contract multiplier, tick size, lot size, currency, roll, session hours (section 11, item 5). |
| Staleness | none | Entry and stop levels are from the analysis date; a proposal needs a price check and expiry. |
| Paper execution | none; no broker code exists | A paper-trading ledger or paper broker adapter that records fills, P&L and exits. Live endpoints are forbidden by `CLAUDE.md`. |
| Audit | state log JSON and memory log | Record the full proposal, the risk decision and the paper fill so outcomes settle per trade, not per rating. |

Smallest useful change, once approved: one new Pydantic `TradeProposal` (direction, entry, stop, take profit, size,
rationale, expiry) produced after the Portfolio Manager, validated and sized by plain code, never written by the LLM
alone.

### 12.1 Implemented: TradeProposal and the plain-code risk manager

- **TradeProposal** (`agents/schemas.py`): ticker, direction (long / short / flat), entry, stop_loss, take_profit,
  risk_percent, rationale, valid_until. The Portfolio Manager now produces it in the same structured call as its
  rating, after the risk debate, with the Trader's proposal in its prompt. It is the single source of truth.
- **Validation** (`trade.py`, no LLM): prices positive and finite; long needs stop < entry < take-profit and short the
  reverse; risk_percent positive; valid_until a date within 30 days after the analysis date; direction must agree with
  the rating (a Hold allows no new trade). The run's ticker overrides whatever the model wrote. Anything invalid
  becomes flat, with the reasons logged and kept in `trade_notes`.
- **Failure handling:** a failed structured call is retried once, then the rating falls back to free text and the
  trade to flat.
- **Risk manager** (`risk/`, no LLM): a graph node after the Portfolio Manager. Output is `risk_decision` in state and
  one JSON line per decision in `<risk_dir>/decisions.jsonl` (default `~/.tradingagents/risk/`).
  Statuses: approve, shrink, reject, no_trade (flat). It fails closed: missing ATR or price, an unreadable ledger or
  calendar, or any exception rejects the trade.
- **Limits** all live in `tradingagents/risk/risk_limits.toml` (copy it and set `TRADINGAGENTS_RISK_LIMITS` or the
  `risk_limits_path` config key): equity 10,000; max 1% risk per trade; stop at least 1 ATR; reward-to-risk at least
  1.5; daily 2% and weekly 5% realized-loss caps; 50% notional cap per correlated group (gold/silver, Nasdaq/tech);
  30-minute news blackout; kill switch.
- **Additions beyond the list you gave:** no leverage (a position never exceeds the account) and a stale-price check
  (entry within 2 ATR of the last close), because a tight stop would otherwise size a position larger than the
  account, and an entry far from the market would pass every other rule.
- **News calendar:** `tradingagents/risk/high_impact_events.csv` holds 34 events to the end of 2027 (8 FOMC decisions,
  13 CPI releases, 13 jobs reports), each row citing its federalreserve.gov or bls.gov page. Times are written in
  America/New_York and converted to UTC in code, so daylight saving is handled; each row has its own
  `minutes_before` and `minutes_after` (FOMC days block 13:30 to 16:00 ET). The FOMC statement time (14:00) is assumed,
  and the 2027 Fed dates are tentative until confirmed at the prior meeting. 2027-10-26/27 is a strategy meeting, not
  a decision. A missing or malformed calendar rejects every trade.
- **Not done:** loss caps count realized P&L only. Nothing in a run creates paper orders by itself; `paper submit` does.
- **Kill switch:** `kill_switch.engaged = true` in the limits file, or a file named `KILL_SWITCH` in the risk
  directory (`set_kill_switch(limits, True)`).

### 12.2 Implemented: paper executor and agent track record

Simulated and internal: no broker connection. Code in `tradingagents/paper/`, commands in `cli/paper.py`.

- **Commands:** `tradingagents paper submit GLD --date 2026-12-02 [--order-type limit|market]` queues the run's
  approved or shrunk trade (read from its state log); `tradingagents paper update [--as-of DATE]` fills orders and
  walks every open position over new daily bars (idempotent); `tradingagents paper account` prints equity, open
  positions, pending orders, closed trades, P&L and the agent track record. Submitting is explicit: nothing in a
  run or a backtest creates paper orders by itself.
- **Fills:** a market entry fills at the next bar's open, moved against the trader by `slippage_bps`. A limit entry
  fills only if a bar before `valid_until` trades *through* it (a touch is not a fill), at the limit or at a better
  open; otherwise it expires. A market order that opens past its own target is cancelled.
- **Exits, per bar:** a stop closes at the stop, or at the open if the bar gapped through it; a take-profit closes at
  the target price; when one bar reaches both, the stop is assumed first. On the bar where a limit order fills only
  the stop counts, because the target may have been reached before the fill.
- **Costs:** under `[execution]` in `risk_limits.toml`: `slippage_bps` (2), `commission_per_order` (a conservative $1,
  charged on the entry fill and again on the exit, so a round trip is $2), plus optional `commission_per_unit` and
  `commission_pct`. Orders that never fill cost nothing.
- **Books:** realized P&L goes to the ledger on the bar's date, so the daily and weekly loss caps read it; waiting
  orders and open positions count toward the group exposure caps. Unrealized P&L is marked to the last close the
  executor saw. The R-multiple is net P&L over the risk the manager sized (units times the planned entry-to-stop).
- **Track record:** at submission every call in the run is read from its state log; when the position closes each is
  settled and stored per agent in the ledger. Nothing calls a model: the agents write the lines below in the same call
  as their prose and code reads them back (`agents/stance.py`).
  - *Direction calls*, scored right or wrong against the entry-to-exit move, with the R of taking that side (the mirror
    of the trade's gross R if it disagreed) and the confidence kept: the Market, News, Fundamentals and Sentiment
    analysts (a last line `STANCE: direction=bullish|bearish|neutral; confidence=1-5`, free-text report above it; the
    Sentiment Analyst's structured report carries the same two fields), the Research Manager, the Trader, and the
    Portfolio Manager's rating and trade.
  - *Probability calls*, scored with a Brier score `(p - outcome)^2` (0.25 is a coin flip, lower is better, confident
    misses cost most): the Bull and Bear each end with `PROBABILITY: 0-100` that their side is right (the price rises,
    or falls, over the life of the trade); the Aggressive, Conservative and Neutral risk debaters each end with
    `PROBABILITY: 0-100` that the trade loses (net P&L below zero), whichever side they argued. The line is kept out of
    the argument the others answer. The same `trade_loses` event is ready for the Devil's Advocate. The risk debaters
    assess the Trader's proposal while the executed trade is the Portfolio Manager's, so they are scored only when
    the executed trade has the Trader's direction; otherwise the row is kept with its probability, left unscored, and
    the reason (`unscored_reason`) is logged. A call
    with no readable line is recorded and left unscored. `agent_stats()` gives hits, mean R and mean Brier per agent: the leaderboard's data.
- **Limits of the simulation:** daily bars only, so intraday order is guessed (pessimistically). No partial fills,
  no overnight financing, no dividends, and futures contract specifications are not modelled.

### 12.3 Making a tradeable proposal reachable

Five real runs in a row ended flat. The causes were in the prompts, not the risk manager: the agents did not know the
limits (stops came out under one ATR from entry), nobody told them the book was empty (so "Underweight" became "trim an
existing holding"), the Fed date was a guess, and the Portfolio Manager's structured call failed on Sonnet 5.5. Changes:

- **Trade rules in the prompt** (`risk/rules_context.py`): at run start code works out, from the real ATR and last
  close and the limits file, the minimum long and short stop prices, the minimum targets, the entry band and the risk in
  money. The Trader and the Portfolio Manager read it. No usable ATR: it says so and gives no prices.
- **The real book** (`paper/portfolio.py`): with no book given, a run reads the paper ledger's open positions and cash.
  An empty ledger is a true flat book; an unreadable one claims nothing; a backtest never uses it
  (`paper_portfolio_context`). The context says that with no position a Sell or Underweight view is a new short or flat,
  and a flat rationale that talks of trimming anyway is noted and logged.
- **Shorts** (`allow_shorts` under `[per_trade]`, on): same rules as longs with the stop above entry.
- **Calendar in every agent's context** (`risk/calendar_context.py`): the next three events with New York dates, days
  after the analysis date and blackout windows, riding on the instrument context every agent reads.
- **Portfolio Manager on JSON-schema output** for Anthropic (`bind_structured(..., method="json_schema")`); Claude
  Sonnet 5.5 does not support the forced tool call the default needs. The Research Manager still uses the default
  method and has not failed so far.
- **Reddit off** (`reddit_enabled`), and the Market Analyst's table is the last 30 rows without all-zero columns
  (`price_table_max_rows`); indicators still read the full history.

## 13. Module map

```
tradingagents/
  default_config.py        config defaults + TRADINGAGENTS_* env overrides
  graph/                   trading_graph.py (orchestrator), setup.py (edges), conditional_logic.py,
                           propagation.py (initial state), analyst_execution.py, checkpointer.py
  agents/                  analysts/, researchers/, managers/, trader/, risk_mgmt/,
                           state.py, schemas.py (Pydantic), structured.py, rating.py, tools.py,
                           context.py (instrument/portfolio/language), post_screen.py (TypeSafe)
  llm_clients/             factory.py + per-provider clients, model_catalog.py, capabilities.py, validators.py
  dataflows/               router.py, config.py, date_window.py, symbols.py, vendors/{yahoo,alpha_vantage,
                           sec_edgar,fred,polymarket,reddit,stocktwits}
  memory/                  log.py, settlement.py, reflection.py
  portfolio.py             optional holdings/cash input
  backtest.py              grid runner + scoring
  reporting.py, report_html.py
cli/                       Typer + questionary + rich front end
```

## 14. Repository notes

- Fork: `abinsiju/TradingAgents`; remote `upstream` = `TauricResearch/TradingAgents`.
- Upstream `main` (v1.0.1, TypeScript) is untouched; this work lives on `legacy-0.7.x`.
- Upstream ships `LICENSE` (Apache-2.0) but **no `NOTICE` file** in either branch.
