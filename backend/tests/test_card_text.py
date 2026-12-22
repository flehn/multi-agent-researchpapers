import pytest
from paper_core.card_text import without_em_dashes
from paper_core.feed import PaperFact


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The routine itself — regular activity — may matter.", "The routine itself, regular activity, may matter."),
        ("a single small trial—though more", "a single small trial, though more"),
        ("Yes – it helped", "Yes, it helped"),
        ("It helped - a lot", "It helped, a lot"),
        ("Walking, — it helped —.", "Walking, it helped."),
        ("in 5—10 weeks", "in 5–10 weeks"),
        ("5–10 weeks, long-term, r = -0.12, n - k, 5 - 3", "5–10 weeks, long-term, r = -0.12, n - k, 5 - 3"),
    ],
)
def test_em_dashes_become_plain_punctuation(raw: str, expected: str) -> None:
    assert without_em_dashes(raw) == expected


def test_fact_texts_have_no_em_dashes_but_the_quote_is_kept() -> None:
    fact = PaperFact(
        paper_id="p1",
        paper_title="Walking — a trial",
        claim_text="Walking helped — but only after dinner.",
        highlight_phrase="helped — but only",
        evidence_quote="Walking helped—after dinner.",
        glossary=[{"term": "RCT", "plain_meaning": "A trial — people are assigned by chance."}],
    )
    assert fact.claim_text == "Walking helped, but only after dinner."
    assert fact.highlight_phrase in fact.claim_text
    assert "—" not in fact.glossary[0].plain_meaning
    assert fact.evidence_quote == "Walking helped—after dinner."
    assert fact.paper_title == "Walking — a trial"
