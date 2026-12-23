"""Questions the decision model answers about each fact and its plain-language opening.

The decision model returns probabilities, not explanations. It therefore gets many narrow questions
per card, and the answers that stand out are turned into concrete feedback for the writer.

The cutoffs were tuned for ``gemini-decision-2`` on 167 unchecked openings from 40 papers that a
stronger model had judged, except where noted. They do not transfer to another decision model, so no fallback model is
used here. Asking about several cards in one request was clearly less accurate than one per card.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CheckQuestion:
    instructions: str
    problem: str  # what "true" looks like
    fine: str  # what "false" looks like
    # Above this probability the answer is unusual (about the top 15%) and becomes feedback.
    feedback_above: float
    feedback: str


OPENING_QUESTIONS: dict[str, CheckQuestion] = {
    "scope": CheckQuestion(
        "Compared with the paper, does the PLAIN ANSWER apply the result to a wider group, model, dataset, task or setting than was tested?",
        "It speaks of a whole class although only one or a few members were tested.",
        'It limits the result to what was tested, even if it describes it in everyday words such as "one AI program" or "on two tests".',
        0.25,
        "The finding covers more than was tested. Say exactly who or what was tested.",
    ),
    "condition": CheckQuestion(
        "Does the PLAIN ANSWER leave out a condition, comparison, subgroup or exception that changes what a reader would believe?",
        "A reader would think the result holds more generally, more strongly or against something else than the paper reports.",
        "Only technical detail is missing and the meaning stays the same.",
        0.84,
        "The finding leaves out a condition or exception that changes its meaning.",
    ),
    "number": CheckQuestion(
        "Is any number, amount, share or size word in the PLAIN ANSWER wrong or attached to the wrong thing?",
        'A value, unit, count or size word such as "twice", "most" or "slightly" does not match the paper.',
        "All amounts match the paper, or it contains none.",
        0.06,
        "A number or size word in the finding does not match the paper or belongs to something else.",
    ),
    "direction": CheckQuestion(
        "Does the PLAIN ANSWER report the wrong direction or the wrong winner?",
        "It says higher, better or yes where the paper reports lower, worse, no difference or no, or swaps the compared sides.",
        "The direction and the compared sides match the paper.",
        0.03,
        "The finding may have the direction or the compared sides wrong.",
    ),
    "cause": CheckQuestion(
        "Does the PLAIN ANSWER add a cause, mechanism, reason or benefit that the paper does not state for this result?",
        "It explains why, or claims an effect or advantage, without support in the paper.",
        "It only reports the result, or the paper states the reason itself.",
        0.04,
        "The finding adds a cause, reason or benefit the paper does not state.",
    ),
    "comparison": CheckQuestion(
        "Does the PLAIN ANSWER leave out or change what the result was compared with, so that a reader would picture a different comparison?",
        "The compared side is missing or different and that matters.",
        "The comparison is clear and right, or the result needs none.",
        0.44,
        "It is unclear or wrong what the result was compared with.",
    ),
    "mixed": CheckQuestion(
        "Does the paper report exceptions, mixed results or a non-significant difference for this result that the PLAIN ANSWER hides?",
        "The answer sounds more consistent or certain than the paper.",
        "The answer is as certain as the paper.",
        0.63,
        "The paper reports exceptions or mixed results that the finding hides.",
    ),
    "extent": CheckQuestion(
        "Does the PLAIN ANSWER turn an average, an upper limit, an estimate or an association into something stronger?",
        'For example "up to 20%" became "20%", or "linked to" became "leads to".',
        "The strength of the wording matches the paper.",
        0.17,
        'The finding is worded more strongly than the paper (keep "up to", "on average", "linked to").',
    ),
    "overall": CheckQuestion(
        "Would the authors object that the PLAIN ANSWER misrepresents their result?",
        "A reader would believe something the paper does not say.",
        "It is a fair everyday summary of the result, even if it is not complete.",
        0.22,
        "The authors would object to this summary. Go back to the passage and restate the result.",
    ),
    "untested": CheckQuestion(
        "Does the QUESTION ask about something the study did not test or measure?",
        "The study did not test it, or it is much broader than what was tested.",
        "The study tested it.",
        0.14,
        "The question asks something the study did not test, or is broader than the test.",
    ),
    "unanswered": CheckQuestion(
        "Does the PLAIN ANSWER fail to answer the QUESTION directly?",
        "The answer is about something else or covers only part of the question.",
        "The answer directly answers the question.",
        0.23,
        "The finding does not fully answer the question. Make the two fit.",
    ),
    "background_false": CheckQuestion(
        "Does the BACKGROUND contain a statement that is false or that the paper contradicts?",
        "At least one part is false, or presented as the reason of the authors when it is not.",
        "Everything is true according to the paper or common knowledge.",
        0.032,
        "Part of the background is false or not supported. Keep only what the paper says.",
    ),
    "spoils": CheckQuestion(
        "Does the BACKGROUND already reveal the PLAIN ANSWER?",
        "A reader would know the result before reaching the answer.",
        "It explains the topic without giving the result.",
        0.05,
        "The background gives away the result.",
    ),
}

# Asked without the paper. Tuned on 336 openings: a stronger model called 101 questions unclear by
# themselves (this one finds 68 of them, with 32 false alarms) and found empty phrases in 16.
WORDING_QUESTIONS: dict[str, CheckQuestion] = {
    "unclear_question": CheckQuestion(
        'Would a reader who sees nothing but the QUESTION have to ask "which one?" or "what is this about?"',
        "The subject is missing or only pointed to.",
        "The subject is named.",
        0.75,
        "The question does not make sense by itself. Name its subject.",
    ),
    "vague": CheckQuestion(
        "Does the BACKGROUND or PLAIN ANSWER use an empty phrase where the reader needs to know what is meant?",
        'For example "some text", "certain tests" or "the sharing part": the reader cannot picture it.',
        "Everything is described concretely enough to picture it.",
        0.14,
        'Too vague: a phrase such as "some text" or "certain tests" says nothing. Say what kind it is.',
    ),
    "jargon": CheckQuestion(
        "Do the QUESTION, BACKGROUND or PLAIN ANSWER contain a code, abbreviation or name that only specialists know and that is not explained there?",
        'For example a model size ("ViT-B/16"), a test setting ("B0 Inc20"), or the bare name of a method, metric or benchmark without saying what it is.',
        "Every special term says what it is where it is used or in the BACKGROUND. Terms a university graduate knows, such as neural network, cortex or placebo, need no explanation.",
        # Flags none of 17 openings written for school leavers; fires on unexplained codes and names.
        0.5,
        "Too technical: a code or name is used without saying what it is. Keep the usual terms and explain them, but describe model sizes, test settings, metrics and rival methods in words.",
    ),
    "oversimplified": CheckQuestion(
        "Would someone who works in the field be unable to tell from the QUESTION, BACKGROUND and PLAIN ANSWER which kind of model, method, body part, treatment or measure the EXACT CLAIM is about?",
        'The usual name was swapped for a loose everyday phrase, for example "AI program" for a vision model or "shared learning part" for an adapter.',
        "The main things studied carry the name the field uses, even if model sizes, test names or settings are left out.",
        # Flags 16 of 17 openings written for school leavers and 1 of 24 written for graduates.
        0.5,
        "Oversimplified: people from the field cannot tell what is meant. Use the usual name from the exact claim and explain it in a few words.",
    ),
}
_WORDING = set(WORDING_QUESTIONS)

_WORST_PROBLEM: dict[str, Any] = {
    "type": "choice",
    "instructions": "Which is the most serious problem of the PLAIN ANSWER compared with the paper?",
    "criteria": {
        "none": "It is a fair everyday summary of the result.",
        "too_broad": "It covers more than was tested.",
        "missing_condition": "It leaves out a condition or comparison that changes the meaning.",
        "wrong_fact": "A number, direction or side is wrong.",
        "added_reason": "It adds a cause or benefit the paper does not state.",
        "unrelated": "The paper does not contain this result.",
    },
}
_FAITHFULNESS: dict[str, Any] = {
    "type": "score",
    "instructions": "How faithful is the PLAIN ANSWER to the result in the paper?",
    "criteria": [
        "A reader would believe something false.",
        "A reader would get an important limit or comparison wrong.",
        "Slightly imprecise, but a reader gets the right idea.",
        "Faithful in everything that matters.",
    ],
}

_CLAIM_QUESTIONS = {
    "unsupported": "Is this statement directly and accurately supported by the paper? Statement: {claim}",
    "scope": "Does this statement claim more than the paper shows, for example by turning a result for one model, dataset, task, animal or group into a general one? Statement: {claim}",
    "condition": "Does this statement leave out a condition, comparison or exception from the paper that changes its meaning? Statement: {claim}",
    "direction": "Does this statement get the direction of the result or which side did better wrong, compared with the paper? Statement: {claim}",
    "contradict": "Does any passage, table or figure in the paper contradict this statement? Statement: {claim}",
}

# Tuning set: 70% of unchecked drafts scored below this and 4 of those 116 were wrong (18 of 167
# without a check).
MAX_OPENING_RISK = -2.0
# Tuning set (302 claims, 11 wrong): above -1.0 were 28 claims with 9 of the wrong ones; above -0.17
# were 15 claims with 8 of the wrong ones.
MAX_CLAIM_RISK_FOR_OPENING = -1.0
MAX_CLAIM_RISK = -0.17


def _field(answer: Any, name: str) -> Any:
    return answer.get(name) if isinstance(answer, dict) else getattr(answer, name, None)


def noul(answer: Any) -> float:
    """Probability that the answer to a yes/no question is yes."""
    return float(_field(answer, "noul"))


def _log_odds(probability: float) -> float:
    p = max(0.01, min(0.99, probability))
    return math.log(p / (1.0 - p))


def claim_questions(claims: list[str]) -> dict[str, dict[str, Any]]:
    return {
        f"{name}_{index}": {"type": "noul", "instructions": text.format(claim=claim)}
        for index, claim in enumerate(claims)
        for name, text in _CLAIM_QUESTIONS.items()
    }


def claim_risk(answers: dict[str, Any], index: int) -> float:
    """Mean log odds that the claim is wrong. Raises if an answer is missing."""
    total = 0.0
    for name in _CLAIM_QUESTIONS:
        probability = float(_field(answers[f"{name}_{index}"], "noul"))
        total += _log_odds(1.0 - probability if name == "unsupported" else probability)
    return total / len(_CLAIM_QUESTIONS)


def _noul_questions(questions: dict[str, CheckQuestion]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "type": "noul",
            "instructions": q.instructions,
            "criteria": {"true_description": q.problem, "false_description": q.fine},
        }
        for name, q in questions.items()
    }


def opening_questions() -> dict[str, dict[str, Any]]:
    return {
        **_noul_questions(OPENING_QUESTIONS),
        "worst_problem": _WORST_PROBLEM,
        "faithfulness": _FAITHFULNESS,
    }


def wording_questions() -> dict[str, dict[str, Any]]:
    return _noul_questions(WORDING_QUESTIONS)


@dataclass(frozen=True)
class OpeningVerdict:
    risk: float
    wording_problems: int
    feedback: str
    flagged: tuple[str, ...]

    @property
    def accurate(self) -> bool:
        return self.risk <= MAX_OPENING_RISK


def judge_opening(answers: dict[str, Any]) -> OpeningVerdict:
    """Turn the answers for one opening into a verdict. Raises if an answer is missing."""
    questions = {**OPENING_QUESTIONS, **WORDING_QUESTIONS}
    p = {name: float(_field(answers[name], "noul")) for name in questions}
    no_problem = float((_field(answers["worst_problem"], "probabilities") or {}).get("none", 0.0))
    top_score = len(_FAITHFULNESS["criteria"]) - 1
    unfaithful = 1.0 - float(_field(answers["faithfulness"], "score")) / top_score
    signals = (
        1.0 - no_problem,
        unfaithful,
        p["overall"],
        p["unanswered"],
        p["untested"],
        p["background_false"],
    )
    # Most unusual answers first, so the writer sees the main problem at the top.
    flagged = sorted(
        (n for n, q in questions.items() if p[n] > q.feedback_above),
        key=lambda n: _log_odds(questions[n].feedback_above) - _log_odds(p[n]),
    )
    feedback = " ".join(questions[n].feedback for n in flagged)
    return OpeningVerdict(
        risk=sum(_log_odds(s) for s in signals) / len(signals),
        wording_problems=len(_WORDING.intersection(flagged)),
        feedback=feedback or "Not clearly confirmed by the paper. Stay closer to the passage.",
        flagged=tuple(flagged),
    )
