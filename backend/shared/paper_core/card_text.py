"""Wording rules for text that models write for fact cards."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AfterValidator

NO_DASHES_RULE = (
    'Never use an em dash ("—"), or " - " in its place. Use a comma, a colon or a new sentence.'
)

# Cards are read by newcomers and by people who work in the field.
TERMS_RULE = (
    "Call the thing studied by the name its field uses, as exactly as a textbook would (a vision "
    "model, a large language model, an adapter, the prefrontal cortex, insulin resistance), and "
    "explain a term a newcomer may not know in a few words where it first appears. Never swap it for "
    'a made-up everyday phrase ("AI program", "shared learning part", "picture test"): newcomers '
    "learn nothing from it and experts cannot tell what is meant. Use the same name for the same "
    "thing throughout the card."
)

# An em dash, or another dash set between spaces as a stand-in for one. Hyphenated words, number
# ranges ("5–10") and minus signs are left alone.
_DASH_RE = re.compile(
    r"\s*—\s*|\s+(?:–|--)\s+|(?<=[^\W\d_]{2})\s+-\s+(?=[^\W\d_])"
)


def without_em_dashes(text: str) -> str:
    """Replace em dashes with plain punctuation. Never use it on quotes from a paper."""

    def replacement(match: re.Match[str]) -> str:
        before, after = text[: match.start()], text[match.end() :]
        if not before or not after or after[0] in ",.;:!?)":
            return ""
        if before[-1].isdigit() and after[0].isdigit():
            return "–"
        return " " if before[-1] in ",.;:!?(" else ", "

    return _DASH_RE.sub(replacement, text)


CardText = Annotated[str, AfterValidator(without_em_dashes)]
