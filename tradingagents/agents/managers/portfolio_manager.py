"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
    get_trade_rules_from_state,
)
from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, invoke_structured
from tradingagents.trade import (
    phantom_holding_notes,
    render_trade_proposal,
    validate_trade_proposal,
)


def create_portfolio_manager(llm):
    # JSON-schema output: Claude Sonnet 5.5 does not support the forced tool call the default method relies on.
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager", method="json_schema")

    def portfolio_manager_node(state) -> dict:
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}

{portfolio_context}

{get_trade_rules_from_state(state)}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}
**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the analysts. The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it
- **Trade**: the single executable trade this decision produces. This is the source of truth: the
  Trader's proposal above is your starting point, and you revise it after the risk debate. Its
  direction must agree with your rating (Buy and Overweight: long or flat; Sell and Underweight: short
  or flat; Hold: flat). Use absolute prices. A long needs stop_loss < entry < take_profit; a short needs
  take_profit < entry < stop_loss. Use the trade rules above: the stop at least one ATR from entry and the target at least 1.5 times the stop
  distance, at the prices they work out; give risk_percent as a percent of equity (never more than 1); and set
  valid_until to a date within five days after the analysis date. The portfolio above says what is really
  held: with no position in this instrument, a Sell or Underweight view is a new short or flat, never "trim
  an existing holding". Choose flat, with no levels, when no trade is warranted: the evidence is balanced, or no stop
  and target can satisfy the trade rules. Trimming applies only to a position the portfolio actually shows.

{NO_EXTERNAL_TOOLS}{get_language_instruction()}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        # A failed structured call is tried once more before the free-text fallback.
        ticker = state["company_of_interest"]
        decision = invoke_structured(structured_llm, prompt, "Portfolio Manager", retries=1)
        if decision is not None:
            final_trade_decision = render_pm_decision(decision)
            final_rating = decision.rating.value
            trade, notes = validate_trade_proposal(
                decision.trade, ticker=ticker, trade_date=state.get("trade_date", ""), rating=final_rating)
        else:
            final_trade_decision = llm.invoke(prompt).content
            final_rating = parse_rating(final_trade_decision)
            reason = ("structured output is unavailable for this provider"
                      if structured_llm is None else "structured output failed twice")
            trade, notes = validate_trade_proposal(
                None, ticker=ticker, trade_date=state.get("trade_date", ""), rating=final_rating,
                missing_reason=f"{reason}; the trade falls back to flat")
        notes = [*notes, *phantom_holding_notes(trade, state.get("held_units"))]
        final_trade_decision += "\n\n" + render_trade_proposal(trade, notes)

        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
            "aggressive_probability": risk_debate_state.get("aggressive_probability"),
            "conservative_probability": risk_debate_state.get("conservative_probability"),
            "neutral_probability": risk_debate_state.get("neutral_probability"),
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "trade_proposal": trade.model_dump(mode="json"),
            "trade_notes": notes,
        }

    return portfolio_manager_node
