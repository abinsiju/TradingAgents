"""The machine-readable last lines that let every agent be scored without another model call.

Analysts end their report with a stance line; the Bull and Bear researchers end their argument with a probability
line. Both are written by the model in the same call that writes the prose and read back here with a regular
expression, so the prose stays above them untouched.
"""

from __future__ import annotations

import re

_STANCE = re.compile(r"STANCE:\s*direction\s*=\s*(bullish|bearish|neutral)\s*;\s*confidence\s*=\s*([1-5])\b",
                     re.IGNORECASE)
_PROBABILITY = re.compile(r"^[ \t>*_#-]*PROBABILITY:\s*(\d{1,3}(?:\.\d+)?)\s*%?[ \t*_]*$",
                          re.IGNORECASE | re.MULTILINE)

STANCE_INSTRUCTION = (
    " Finish with one last line, in exactly this form and with nothing after it: "
    "STANCE: direction=<bullish|bearish|neutral>; confidence=<1-5>. The direction is your call on the "
    "instrument's price over the next few weeks, and the confidence runs from 1 (a guess) to 5 (near certain). "
    "Keep the full written report above that line."
)

PROBABILITY_INSTRUCTION = (
    "\n\nFinish with one last line, in exactly this form and with nothing after it: PROBABILITY: <0-100>. It is "
    "your probability, in percent, that your side is right (that the price moves the way you argue over the next "
    "few weeks). Be calibrated: a confident answer that turns out wrong costs more than a cautious one."
)


def parse_stance(text: str | None) -> tuple[str, int] | None:
    """The last ``STANCE:`` line in ``text`` as (direction, confidence 1-5), or None."""
    found = _STANCE.findall(str(text or ""))
    if not found:
        return None
    direction, confidence = found[-1]
    return direction.lower(), int(confidence)


def parse_probability(text: str | None) -> float | None:
    """The last ``PROBABILITY:`` line in ``text`` as a number from 0 to 100, or None if absent or out of range."""
    found = _PROBABILITY.findall(str(text or ""))
    if not found:
        return None
    value = float(found[-1])
    return value if 0 <= value <= 100 else None


def strip_probability(text: str | None) -> str:
    """``text`` without its ``PROBABILITY:`` line, so the other side of the debate argues with the case, not the odds."""
    return _PROBABILITY.sub("", str(text or "")).rstrip()


LOSS_PROBABILITY_INSTRUCTION = (
    "\n\nFinish with one last line, in exactly this form and with nothing after it: PROBABILITY: <0-100>. It is "
    "your probability, in percent, that the trade under review loses money (is stopped out or closes at a loss). "
    "Give your honest estimate, whatever side you were arguing: a confident answer that turns out wrong costs more "
    "than a cautious one."
)
