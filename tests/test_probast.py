"""PROBAST+AI appraisal: item lists, the judgement rules by hand, validation and the Markdown."""

from __future__ import annotations

import pytest

from symphony_dt.governance import (
    PROBAST_AI_CITATION,
    PROBAST_CITATION,
    ProbastAppraisal,
    probast_appraisal,
    probast_items,
)


def _all(answer: str, part: str = "evaluation") -> dict[str, str]:
    return {item["id"]: answer for item in probast_items(part)}


def _judgements(appraisal: ProbastAppraisal) -> dict[str, str]:
    return dict(zip(appraisal.table["domain"], appraisal.table["judgement"], strict=True))


def test_items_cover_four_domains_and_both_parts():
    evaluation, development = probast_items(), probast_items("development")
    assert [d for d in dict.fromkeys(i["domain"] for i in evaluation)] == [
        "participants",
        "predictors",
        "outcome",
        "analysis",
    ]
    # Domains 1 to 3 are shared; analysis has 7 prompts for evaluation and 5 for development.
    count = {p: sum(i["domain"] == "analysis" for i in items) for p, items in (("e", evaluation), ("d", development))}
    assert count == {"e": 7, "d": 5}
    assert len(evaluation) == 18 and len(development) == 16
    assert [i for i in evaluation if i["domain"] != "analysis"] == [i for i in development if i["domain"] != "analysis"]
    assert len({i["id"] for i in evaluation}) == len(evaluation)
    with pytest.raises(ValueError, match="part"):
        probast_items("update")


def test_all_yes_gives_low_everywhere():
    a = probast_appraisal(_all("yes"))
    assert set(_judgements(a).values()) == {"low"}
    assert a.overall_rule == a.overall == "low" and a.overall_reason == ""
    assert a.applicability_overall is None
    assert a.judgement_label == "risk of bias"
    mixed = {k: ("probably yes" if n % 2 else "Y") for n, k in enumerate(_all("yes"))}
    assert probast_appraisal(mixed).overall == "low"


def test_one_no_gives_high_domain_and_overall():
    answers = _all("yes") | {"predictors.blinded": "no"}
    a = probast_appraisal(answers)
    assert _judgements(a) == {"participants": "low", "predictors": "high", "outcome": "low", "analysis": "low"}
    assert a.overall == "high"
    row = a.table.set_index("domain").loc["predictors"]
    assert row["n_unfavourable"] == 1 and row["n_favourable"] == 3
    # Probably no counts as no, and high beats a no information elsewhere.
    answers = _all("yes") | {"outcome.interval": "PN", "analysis.leakage": "no information"}
    a = probast_appraisal(answers)
    assert _judgements(a)["outcome"] == "high" and _judgements(a)["analysis"] == "unclear"
    assert a.overall == "high"


def test_no_information_or_unanswered_gives_unclear():
    a = probast_appraisal(_all("yes") | {"participants.selection": "no information"})
    assert _judgements(a)["participants"] == "unclear" and a.overall == "unclear"
    assert a.table.set_index("domain").loc["participants", "n_no_information"] == 1
    answers = _all("yes")
    del answers["outcome.blinded"]
    a = probast_appraisal(answers)
    assert _judgements(a)["outcome"] == "unclear" and a.overall == "unclear"
    assert set(probast_appraisal({}).table["judgement"]) == {"unclear"}


def test_not_applicable_is_ignored_by_the_rule():
    answers = _all("yes") | {"analysis.class_imbalance": "NA", "analysis.resampling": "not applicable"}
    a = probast_appraisal(answers)
    assert _judgements(a)["analysis"] == "low"
    assert a.table.set_index("domain").loc["analysis", "n_not_applicable"] == 2
    only_na = _all("yes") | {k: "na" for k in _all("yes") if k.startswith("participants.")}
    assert _judgements(probast_appraisal(only_na))["participants"] == "unclear"


def test_override_is_recorded_with_its_reason():
    answers = _all("yes") | {"analysis.beyond_apparent": "no"}
    reason = "Very large development data with bootstrap internal validation."
    a = probast_appraisal(answers, overrides={"analysis": ("low", reason)})
    row = a.table.set_index("domain").loc["analysis"]
    assert row["rule_judgement"] == "high" and row["judgement"] == "low" and row["override_reason"] == reason
    assert a.overall == "low"
    text = a.to_markdown()
    assert reason in text and "| Analysis | high | low |" in text

    b = probast_appraisal(_all("yes"), overall_override=("High", "No external validation of any kind."))
    assert b.overall_rule == "low" and b.overall == "high"
    assert "No external validation of any kind." in b.to_markdown()

    with pytest.raises(ValueError, match="reason"):
        probast_appraisal(answers, overrides={"analysis": ("low", "  ")})
    with pytest.raises(ValueError, match="must be one of"):
        probast_appraisal(answers, overrides={"analysis": ("moderate", "why")})
    with pytest.raises(ValueError, match="pair"):
        probast_appraisal(answers, overall_override=("low",))  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="overrides"):
        probast_appraisal(answers, overrides={"setting": ("low", "why")})


def test_applicability_combines_like_risk_of_bias():
    rate = probast_appraisal
    assert (
        rate({}, applicability=dict.fromkeys(("participants", "predictors", "outcome"), "low")).applicability_overall
        == "low"
    )
    assert (
        rate(
            {}, applicability={"participants": "low", "predictors": "HIGH", "outcome": "unclear"}
        ).applicability_overall
        == "high"
    )
    a = rate({}, applicability={"participants": "low", "predictors": "low"})
    assert a.applicability_overall == "unclear"
    assert a.table.set_index("domain").loc["analysis", "applicability"] == "not rated"
    with pytest.raises(KeyError, match="applicability"):
        rate({}, applicability={"analysis": "low"})
    with pytest.raises(ValueError, match="applicability"):
        rate({}, applicability={"outcome": "medium"})


def test_unknown_ids_and_invalid_answers_raise():
    with pytest.raises(KeyError, match="unknown"):
        probast_appraisal({"participants.nope": "yes"})
    # An evaluation-only id is unknown in the development part.
    with pytest.raises(KeyError, match=r"analysis\.leakage"):
        probast_appraisal({"analysis.leakage": "yes"}, part="development")
    with pytest.raises(ValueError, match=r"answer to predictors\.blinded"):
        probast_appraisal({"predictors.blinded": "maybe"})
    with pytest.raises(ValueError, match="part"):
        probast_appraisal({}, part="both")


def test_markdown_lists_every_domain_prompt_and_both_citations():
    answers = {"participants.data_sources": "yes", "analysis.overfitting": "probably no"}
    a = probast_appraisal(answers, part="development", title="My appraisal")
    assert a.judgement_label == "concern for quality"
    text = a.to_markdown()
    assert text.startswith("# My appraisal\n")
    for heading in ("Participants and data sources", "Predictors", "Outcome", "Analysis"):
        assert f"| {heading} |" in text
    for item in probast_items("development"):
        assert item["prompt"] in text
    assert "Wolff RF" in text and "Moons KGM" in text and "2025;388:e082505" in text
    assert PROBAST_CITATION in text and PROBAST_AI_CITATION in text
    assert "paraphrase" in text and "TO DO" in text
    assert "Overall concern for quality: high." in text
    assert "Overall applicability concern: not rated." in text
    assert "2 of 16 prompts answered." in text
