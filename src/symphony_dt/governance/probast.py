"""A PROBAST+AI appraisal helper for users who appraise prediction model studies, their own included.

PROBAST (Wolff RF et al. Ann Intern Med 2019;170:51-58) appraises prediction model studies in four
domains: participants and data sources, predictors, outcome and analysis. PROBAST+AI (Moons KGM et
al. BMJ 2025;388:e082505) updates it and has two parts. The development part rates concern for the
quality of how a model was built. The evaluation part rates the risk of bias in its performance
estimates. Both parts rate concern for applicability in the first three domains.

The prompts here paraphrase the signalling questions in our own words. They are prompts, not the
tool itself. Use the published tool for the authoritative wording, numbering and elaboration. The
item ids are our own labels, not the published numbers.

Signalling questions take the answers yes, probably yes, probably no, no, no information and, as
PROBAST+AI allows, not applicable. The default domain rule is mechanical. A domain is high when any
answer is no or probably no. It is low when every applicable question is answered yes or probably
yes. It is unclear otherwise, which includes any question left unanswered. PROBAST and PROBAST+AI
both say a no answer does not by itself force a high rating. The assessor may override any domain,
and the override is kept with its reason beside the rule's own judgement.

The overall judgement is low when every domain is low, high when any domain is high and unclear
otherwise. PROBAST allows one documented departure from this. A model evaluated only within its
development data may warrant a high rating even with four low domains. It may still be rated low
if it was fitted on a very large dataset with some form of internal validation. Record such a call
with `overall_override` and its reason.

Answers are not prefilled from a run manifest or a scoring specification. Each signalling question
is a judgement about design and conduct that the package cannot see, so the assessor gives them all.
An appraisal describes the reporting and conduct of a study. It makes no causal, treatment or
deployment claim.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from symphony_dt.labels import validation

__all__ = [
    "PROBAST_AI_CITATION",
    "PROBAST_CITATION",
    "ProbastAppraisal",
    "probast_appraisal",
    "probast_items",
]

PROBAST_CITATION = (
    "Wolff RF, Moons KGM, Riley RD, et al. PROBAST: a tool to assess the risk of bias and applicability "
    "of prediction model studies. Ann Intern Med. 2019;170:51-58."
)
PROBAST_AI_CITATION = (
    "Moons KGM, Damen JAA, Kaul T, et al. PROBAST+AI: an updated quality, risk of bias, and applicability "
    "assessment tool for prediction models using regression or artificial intelligence methods. "
    "BMJ. 2025;388:e082505."
)

PARTS: tuple[str, str] = ("development", "evaluation")
#: What the domain judgement rates in each part.
JUDGEMENT_LABEL: dict[str, str] = {"development": "concern for quality", "evaluation": "risk of bias"}
JUDGEMENTS: tuple[str, str, str] = ("low", "high", "unclear")
APPLICABILITY_DOMAINS: tuple[str, str, str] = ("participants", "predictors", "outcome")

_DOMAINS: tuple[tuple[str, str], ...] = (
    ("participants", "Participants and data sources"),
    ("predictors", "Predictors"),
    ("outcome", "Outcome"),
    ("analysis", "Analysis"),
)

# Answer -> canonical answer. Abbreviations follow the usual PROBAST shorthand.
_ANSWERS: dict[str, str] = {
    "yes": "yes",
    "y": "yes",
    "probably yes": "probably yes",
    "py": "probably yes",
    "probably no": "probably no",
    "pn": "probably no",
    "no": "no",
    "n": "no",
    "no information": "no information",
    "ni": "no information",
    "not applicable": "not applicable",
    "na": "not applicable",
}
_FAVOURABLE = frozenset({"yes", "probably yes"})
_UNFAVOURABLE = frozenset({"no", "probably no"})

_SHARED: tuple[tuple[str, str], ...] = (
    (
        "participants.data_sources",
        "Do the data sources suit the prediction question, for example a cohort for a prognostic model?",
    ),
    ("participants.design", "Does the study design fit the aim, so that how data arose does not distort predictions?"),
    ("participants.selection", "Do the eligibility rules give data that represent the intended target population?"),
    ("predictors.definition", "Is each predictor defined and measured the same way for every participant?"),
    ("predictors.preprocessing", "Is any transformation of predictors applied alike to every participant?"),
    ("predictors.blinded", "Were predictors recorded with no access to the outcome?"),
    ("predictors.availability", "Would every predictor be at hand at the moment the model is meant to be used?"),
    ("outcome.definition", "Is the outcome defined and measured in a way that suits the question?"),
    ("outcome.consistency", "Is the outcome defined and measured the same way for every participant?"),
    ("outcome.blinded", "Was the outcome determined with no knowledge of the predictors?"),
    ("outcome.interval", "Is the gap between predictor and outcome measurement right for the question?"),
)
_ANALYSIS: dict[str, tuple[tuple[str, str], ...]] = {
    "development": (
        ("analysis.sample_size", "Are the participants and events enough for the complexity of the model?"),
        (
            "analysis.predictor_handling",
            "Are continuous and categorical predictors handled without needless loss of information?",
        ),
        ("analysis.missing_data", "Are missing or censored data handled in a principled way?"),
        ("analysis.class_imbalance", "If class imbalance was corrected, were the predicted risks recalibrated?"),
        ("analysis.overfitting", "Were steps taken to limit or correct overfitting?"),
    ),
    "evaluation": (
        ("analysis.beyond_apparent", "Does the evaluation go beyond performance on the data used to fit the model?"),
        ("analysis.sample_size", "Is the evaluation sample large enough for precise performance estimates?"),
        ("analysis.missing_data", "Are missing or censored data handled in a principled way?"),
        (
            "analysis.class_imbalance",
            "If imbalance was corrected in training, was performance measured on data without that correction?",
        ),
        ("analysis.leakage", "If data were split, was leakage between training and test data avoided?"),
        ("analysis.resampling", "If resampling was used, did each resample repeat every modelling step?"),
        (
            "analysis.measures",
            "Were calibration, discrimination and clinical usefulness each assessed in a suitable way?",
        ),
    ),
}


def _check_part(part: str) -> None:
    if part not in PARTS:
        raise ValueError(f"part must be one of {list(PARTS)}, got {part!r}")


def _items(part: str) -> tuple[tuple[str, str], ...]:
    _check_part(part)
    return (*_SHARED, *_ANALYSIS[part])


def _judgement(value: str, what: str) -> str:
    j = str(value).strip().lower()
    if j not in JUDGEMENTS:
        raise ValueError(f"{what} must be one of {list(JUDGEMENTS)}, got {value!r}")
    return j


def _combine(judgements: list[str]) -> str:
    """Return high if any is high, low if all are low, and unclear otherwise."""
    if "high" in judgements:
        return "high"
    if judgements and all(j == "low" for j in judgements):
        return "low"
    return "unclear"


def _override(value: tuple[str, str], what: str) -> tuple[str, str]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{what} must be a (judgement, reason) pair")
    judgement, reason = value
    if not str(reason).strip():
        raise ValueError(f"{what} needs a non-empty reason")
    return _judgement(judgement, what), str(reason).strip()


@validation("TESTED")
def probast_items(part: str = "evaluation") -> list[dict[str, str]]:
    """Return the paraphrased signalling prompts as dicts with `id`, `domain`, `heading` and `prompt`.

    `part` is "development" (concern for quality) or "evaluation" (risk of bias). The first three
    domains share their prompts; the analysis prompts differ by part.

    Validation: TESTED.
    """
    headings = dict(_DOMAINS)
    out = []
    for item_id, prompt in _items(part):
        domain = item_id.split(".")[0]
        out.append({"id": item_id, "domain": domain, "heading": headings[domain], "prompt": prompt})
    return out


@validation("TESTED")
@dataclass(frozen=True)
class ProbastAppraisal:
    """A PROBAST+AI appraisal: answers, per-domain judgements and the overall judgements.

    `table` has one row per domain. It holds the answer counts, the judgement the rule gives, the
    judgement kept after any override with its reason, and the applicability concern. `overall` is
    the overall risk of bias for the evaluation part, or concern for quality for the development part.

    Validation: TESTED.
    """

    title: str
    part: str
    answers: dict[str, str]
    table: pd.DataFrame
    overall_rule: str
    overall: str
    overall_reason: str
    applicability_overall: str | None

    @property
    def judgement_label(self) -> str:
        """Return "risk of bias" for the evaluation part and "concern for quality" for development.

        Validation: TESTED.
        """
        return JUDGEMENT_LABEL[self.part]

    def to_markdown(self) -> str:
        """Return a Markdown appraisal with every prompt, its answer and the domain judgements.

        Unanswered prompts are marked TO DO.

        Validation: TESTED.
        """
        label = self.judgement_label
        part_name = "model development" if self.part == "development" else "model evaluation"
        lines = [
            f"# {self.title}",
            "",
            f"Source: {PROBAST_AI_CITATION} Earlier version: {PROBAST_CITATION}",
            "",
            "The prompts paraphrase the signalling questions. Use the published tool for the authoritative "
            "wording and numbering.",
            "",
            f"Part: {part_name}, rating {label}.",
            "",
            "## Signalling questions",
            "",
            "| domain | id | prompt | answer |",
            "|---|---|---|---|",
        ]
        headings = dict(_DOMAINS)
        items = _items(self.part)
        for item_id, prompt in items:
            heading = headings[item_id.split(".")[0]]
            lines.append(f"| {heading} | {item_id} | {prompt} | {self.answers.get(item_id, 'TO DO')} |")
        lines += [
            "",
            "## Domain judgements",
            "",
            f"| domain | {label} by rule | {label} | reason for override | applicability concern |",
            "|---|---|---|---|---|",
        ]
        for row in self.table.itertuples(index=False):
            reason = str(row.override_reason).replace("|", "/")
            lines.append(f"| {row.heading} | {row.rule_judgement} | {row.judgement} | {reason} | {row.applicability} |")
        overall = f"Overall {label}: {self.overall}."
        if self.overall_reason:
            overall += f" The rule gives {self.overall_rule}; overridden because: {self.overall_reason}"
        applicability = self.applicability_overall or "not rated"
        lines += [
            "",
            overall,
            "",
            f"Overall applicability concern: {applicability}.",
            "",
            f"{len(self.answers)} of {len(items)} prompts answered.",
        ]
        return "\n".join(lines) + "\n"


@validation("TESTED")
def probast_appraisal(
    answers: Mapping[str, str],
    *,
    part: str = "evaluation",
    applicability: Mapping[str, str] | None = None,
    overrides: Mapping[str, tuple[str, str]] | None = None,
    overall_override: tuple[str, str] | None = None,
    title: str = "PROBAST+AI appraisal",
) -> ProbastAppraisal:
    """Judge each domain and the study overall from signalling answers keyed by item id.

    Answers are yes, probably yes, probably no, no, no information or not applicable, or their
    abbreviations Y, PY, PN, N, NI and NA. Unknown ids and answers raise, so a typo cannot hide an
    item. `applicability` rates participants, predictors and outcome as low, high or unclear; a
    domain left out counts as unclear. `overrides` maps a domain to a (judgement, reason) pair, and
    `overall_override` does the same for the overall judgement. See the module docstring for the rules.

    Validation: TESTED.
    """
    items = _items(part)
    ids = [i for i, _ in items]
    unknown = sorted(set(answers) - set(ids))
    if unknown:
        raise KeyError(f"unknown signalling question ids {unknown}")
    clean: dict[str, str] = {}
    for item_id in ids:
        if item_id not in answers:
            continue
        raw = answers[item_id]
        key = str(raw).strip().lower()
        if key not in _ANSWERS:
            raise ValueError(f"answer to {item_id} must be one of {sorted(set(_ANSWERS.values()))}, got {raw!r}")
        clean[item_id] = _ANSWERS[key]

    domain_names = [d for d, _ in _DOMAINS]
    over = dict(overrides or {})
    bad = sorted(set(over) - set(domain_names))
    if bad:
        raise KeyError(f"unknown domains in overrides {bad}")
    rated = dict(applicability or {})
    bad = sorted(set(rated) - set(APPLICABILITY_DOMAINS))
    if bad:
        raise KeyError(f"applicability is rated for {list(APPLICABILITY_DOMAINS)} only, not {bad}")

    rows: list[dict[str, Any]] = []
    for domain, heading in _DOMAINS:
        domain_ids = [i for i in ids if i.startswith(domain + ".")]
        given = [clean[i] for i in domain_ids if i in clean]
        applicable = [a for a in given if a != "not applicable"]
        n_unanswered = len(domain_ids) - len(given)
        if any(a in _UNFAVOURABLE for a in applicable):
            rule = "high"
        elif applicable and n_unanswered == 0 and all(a in _FAVOURABLE for a in applicable):
            rule = "low"
        else:
            rule = "unclear"
        judgement, reason = rule, ""
        if domain in over:
            judgement, reason = _override(over[domain], f"override for {domain}")
        if domain not in APPLICABILITY_DOMAINS or applicability is None:
            concern = "not rated"
        else:
            concern = _judgement(rated.get(domain, "unclear"), f"applicability for {domain}")
        rows.append(
            {
                "domain": domain,
                "heading": heading,
                "n_questions": len(domain_ids),
                "n_answered": len(given),
                "n_favourable": sum(a in _FAVOURABLE for a in given),
                "n_unfavourable": sum(a in _UNFAVOURABLE for a in given),
                "n_no_information": given.count("no information"),
                "n_not_applicable": given.count("not applicable"),
                "rule_judgement": rule,
                "judgement": judgement,
                "override_reason": reason,
                "applicability": concern,
            }
        )
    table = pd.DataFrame(rows)
    overall_rule = _combine(list(table["judgement"]))
    overall, overall_reason = overall_rule, ""
    if overall_override is not None:
        overall, overall_reason = _override(overall_override, "overall_override")
    applicability_overall = None
    if applicability is not None:
        concerns = list(table.loc[table["domain"].isin(APPLICABILITY_DOMAINS), "applicability"])
        applicability_overall = _combine(concerns)
    return ProbastAppraisal(
        title=title,
        part=part,
        answers=clean,
        table=table,
        overall_rule=overall_rule,
        overall=overall,
        overall_reason=overall_reason,
        applicability_overall=applicability_overall,
    )
