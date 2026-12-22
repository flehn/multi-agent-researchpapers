"""Punctuation rules for text that models write for fact cards."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AfterValidator

NO_DASHES_RULE = (
    'Never use an em dash ("—"), or " - " in its place. Use a comma, a colon or a new sentence.'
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
