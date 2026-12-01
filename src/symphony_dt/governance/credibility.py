"""A model credibility plan in the style of ASME V&V 40, filled from run manifests where it can be.

Method. ASME V&V 40-2018 sets out a risk-informed way to plan the credibility of a computational
model. The user states a question of interest and the context of use, the role the model plays in
answering it. Model risk combines model influence, the weight of the model in the decision, with
decision consequence, the harm of a wrong decision. Model risk then sets a goal for each
credibility factor. The factors fall under verification, validation and applicability. The FDA
guidance of November 2023 on computational modelling in device submissions uses the same framework.

This module paraphrases those concepts in its own words. Factor names follow the grouping of the
standard, but the goals and evidence lists are this package's suggestions for a Bayesian forecasting
model. The matrix that maps influence and consequence to model risk is an illustrative mapping:
the standard leaves the matrix to the user. Read the standard for the authoritative text.

Evidence is taken from run manifests only where a manifest records it. These fields are the model
source digest, gate verdicts, the frozen scoring specification and held-out split counts. The Stan
data digest and the dataset fingerprint are read too. Everything else is listed as to be supplied. The plan never
marks a goal as met. It is a template for the user's own credibility assessment.

Scope. symphony-dt makes no claim that any context of use is supported. Its forecasts are
associational, with no causal, treatment or deployment claim.

References: ASME V&V 40-2018, Assessing Credibility of Computational Modeling through Verification
and Validation: Application to Medical Devices. US FDA, Assessing the Credibility of Computational
Modeling and Simulation in Medical Device Submissions, final guidance, November 2023.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pandas as pd

from symphony_dt.errors import ModelIntegrityError
from symphony_dt.governance.manifest import RunManifest
from symphony_dt.labels import validation

__all__ = [
    "CREDIBILITY_CITATIONS",
    "CREDIBILITY_DISCLAIMER",
    "MODEL_RISK_MATRIX",
    "RISK_LEVELS",
    "CredibilityEvidence",
    "CredibilityFactor",
    "CredibilityPlan",
    "credibility_plan",
    "model_risk",
]

#: The three levels used for model influence, decision consequence and model risk, in rising order.
RISK_LEVELS: Final[tuple[str, str, str]] = ("low", "medium", "high")

#: Illustrative mapping of (model influence, decision consequence) to model risk. The standard
#: leaves this matrix to the user; replace it with your own when your setting calls for it.
MODEL_RISK_MATRIX: Final[Mapping[tuple[str, str], str]] = {
    ("low", "low"): "low",
    ("low", "medium"): "low",
    ("low", "high"): "medium",
    ("medium", "low"): "low",
    ("medium", "medium"): "medium",
    ("medium", "high"): "high",
    ("high", "low"): "medium",
    ("high", "medium"): "high",
    ("high", "high"): "high",
}

CREDIBILITY_CITATIONS: Final[tuple[str, str]] = (
    "ASME V&V 40-2018. Assessing Credibility of Computational Modeling through Verification and Validation: "
    "Application to Medical Devices. New York: American Society of Mechanical Engineers; 2018.",
    "US Food and Drug Administration. Assessing the Credibility of Computational Modeling and Simulation in "
    "Medical Device Submissions. Final guidance, November 2023 (docket FDA-2021-D-0980).",
)

CREDIBILITY_DISCLAIMER: Final[str] = (
    "This plan is a template for the user's own credibility assessment. "
    "It states goals and lists evidence; it does not judge whether any goal is met. "
    "symphony-dt makes no claim that any context of use is supported, and makes no deployment claim. "
    "The model risk matrix is an illustrative mapping, since ASME V&V 40 leaves the matrix to the user. "
    "Factor names and goals paraphrase the standard; read the standard for the authoritative text. "
    "The FDA guidance addresses physics-based, mechanistic and other first-principles models; "
    "the user judges whether it applies to their model."
)

_GROUPS: Final[tuple[str, str, str]] = ("verification", "validation", "applicability")
_NOT_FOUND = "to be supplied"
_FROM_MANIFEST = "found in manifest"
_FROM_USER = "supplied by the user"


@dataclass(frozen=True)
class _Item:
    key: str
    needed_from: str
    need: str


@dataclass(frozen=True)
class _Factor:
    key: str
    group: str
    name: str
    covers: str
    goals: tuple[str, str, str]
    items: tuple[_Item, ...]


_FACTORS: Final[tuple[_Factor, ...]] = (
    _Factor(
        "code_verification",
        "verification",
        "Code verification",
        "Software quality assurance and checks that the code solves the model as written.",
        (
            "The model source is identified by its digest and the package version that ran is recorded.",
            "The frozen model source passes its digest gate and the test suite passes for that version.",
            "The likelihood and its sampler are checked against known answers or an independent implementation.",
        ),
        (
            _Item("model_digest", "low", "Model name and the sha256 of its Stan source."),
            _Item("package_version", "low", "Package version of every run that produced evidence."),
            _Item("sha_gate", "medium", "Output of tools/model_sha_gate.py for that release."),
            _Item("test_suite", "medium", "Test suite report for that package version."),
            _Item("known_answers", "high", "Known-answer checks of the likelihood against an independent code."),
        ),
    ),
    _Factor(
        "calculation_verification",
        "verification",
        "Calculation verification",
        "Numerical error of each computed result, and errors in how the code was used.",
        (
            "Convergence verdicts are reported for every fit, with divergences and any threshold override.",
            "The gate thresholds were fixed before fitting, and every override carries a reason and an author.",
            "Simulation-based calibration checks the inference in the regime of the context of use.",
        ),
        (
            _Item("convergence_gates", "low", "Convergence gate verdicts of each fit: R-hat, bulk ESS, chains."),
            _Item("sampler_warnings", "low", "Divergences and tree depth hits of each fit."),
            _Item("gate_overrides", "low", "Any override of the gate thresholds, with reason and author."),
            _Item("thresholds_prespecified", "medium", "A record that gate thresholds were fixed before fitting."),
            _Item(
                "sbc",
                "high",
                "Simulation-based calibration verdict, such as sbc_report.json; no run manifest records it.",
            ),
        ),
    ),
    _Factor(
        "model_form",
        "validation",
        "Model form",
        "The structure and assumptions of the model, such as its states, links and noise.",
        (
            "The model structure and its main assumptions are stated.",
            "The effect of key structural assumptions is examined, for example with a sensitivity arm.",
            "Alternative structures are compared on held-out data.",
        ),
        (
            _Item("model_card", "low", "Model card with structure, assumptions and known limits."),
            _Item("structural_sensitivity", "medium", "Results of a structural sensitivity arm."),
            _Item("arm_comparison", "high", "Held-out comparison of model arms, such as loo_compare or stacking."),
        ),
    ),
    _Factor(
        "model_inputs",
        "validation",
        "Model inputs",
        "The data and parameters that enter the model, their sources and their uncertainty.",
        (
            "The input data are identified by digest and their preparation is described.",
            "The sensitivity of results to the priors of the main parameters is examined.",
            "Parameter identifiability is examined on simulated data from the model.",
        ),
        (
            _Item("input_digest", "low", "sha256 of the Stan data that entered each fit."),
            _Item("data_card", "low", "Data card of the input data, with counts and preparation."),
            _Item("prior_sensitivity", "medium", "Prior and likelihood sensitivity, such as powerscale_sensitivity."),
            _Item("identifiability", "high", "Identifiability report: contraction and z-scores per parameter."),
        ),
    ),
    _Factor(
        "comparator",
        "validation",
        "Comparator",
        "The observations the model is compared against, and the conditions under which they arose.",
        (
            "The comparator data are named, with their size and how they were held out.",
            "Held-out observations after the anchor did not enter the fit, and the split design is recorded.",
            "An external cohort serves as a comparator beside the development cohort.",
        ),
        (
            _Item("holdout_counts", "low", "Number of held-out targets and test participants."),
            _Item("split_design", "low", "Split design: anchor, held-out fraction and seed."),
            _Item("participant_separation", "medium", "A check that no held-out target entered the fit."),
            _Item(
                "external_cohort", "high", "An external comparator, such as NCER-PD/LuxPARK beside PPMI development."
            ),
        ),
    ),
    _Factor(
        "assessment_of_agreement",
        "validation",
        "Assessment of agreement",
        "How model outputs are compared with the comparator, and how equivalent their inputs are.",
        (
            "Agreement with the comparator is reported with named metrics under a recorded scoring specification.",
            "Acceptance criteria and baselines are fixed before scoring, and every deviation is recorded.",
            "Agreement is reported by subgroup and over the forecast horizon, with uncertainty intervals.",
        ),
        (
            _Item("frozen_specification", "low", "Digest of the scoring specification frozen before scoring."),
            _Item("scores", "low", "Held-out scores with named metrics, such as scores.json; no manifest holds them."),
            _Item("acceptance_criteria", "medium", "Acceptance criteria written down before scoring."),
            _Item("subgroup_agreement", "high", "Agreement by subgroup, such as subgroup_calibration."),
        ),
    ),
    _Factor(
        "applicability",
        "applicability",
        "Applicability",
        "How relevant the validation quantities and conditions are to the context of use.",
        (
            "The validation data and quantities of interest are described against the context of use.",
            "The validation data are checked against the validity envelope and for covariate shift.",
            "The gap between validation conditions and the context of use is argued item by item.",
        ),
        (
            _Item("data_fingerprint", "low", "Fingerprint of each dataset behind the evidence, with its run."),
            _Item("cohorts", "low", "Cohort names and counts of the validation data, from the data card."),
            _Item("envelope", "medium", "Validity envelope report of the validation data."),
            _Item("covariate_shift", "medium", "Covariate-shift report between development and target data."),
            _Item("context_gap", "high", "A written argument linking validation conditions to the context of use."),
        ),
    ),
)

_ITEM_KEYS: Final[frozenset[str]] = frozenset(i.key for f in _FACTORS for i in f.items)


def _level(value: str, what: str) -> str:
    if value not in RISK_LEVELS:
        raise ValueError(f"{what} must be one of {list(RISK_LEVELS)}, got {value!r}")
    return value


@validation("TESTED")
def model_risk(influence: str, consequence: str) -> str:
    """Return the model risk for a model influence and a decision consequence.

    Both take `low`, `medium` or `high`; anything else raises ValueError. The mapping is
    `MODEL_RISK_MATRIX`, an illustrative matrix, since ASME V&V 40 leaves the matrix to the user.

    Validation: TESTED.
    """
    return MODEL_RISK_MATRIX[(_level(influence, "model influence"), _level(consequence, "decision consequence"))]


@validation("TESTED")
@dataclass(frozen=True)
class CredibilityEvidence:
    """One piece of evidence for a credibility factor, with where it came from.

    Validation: TESTED.
    """

    key: str
    value: str
    sources: tuple[str, ...]


@validation("TESTED")
@dataclass(frozen=True)
class CredibilityFactor:
    """One credibility factor of a plan: its goal at the plan's model risk and the evidence it needs.

    `goal` holds the requirements at the plan's risk level and every level below it. `needed` maps
    each evidence key to what is needed. `evidence` holds what manifests or the user supplied.

    Validation: TESTED.
    """

    key: str
    group: str
    name: str
    covers: str
    goal: tuple[str, ...]
    needed: tuple[tuple[str, str, str], ...]
    evidence: tuple[CredibilityEvidence, ...]

    def status(self, key: str) -> str:
        """Return where the evidence for `key` stands: found in manifest, supplied by the user, or to be supplied.

        Validation: TESTED.
        """
        sources = [s for e in self.evidence if e.key == key for s in e.sources]
        if not sources:
            return _NOT_FOUND
        kinds = []
        if any(s != _FROM_USER for s in sources):
            kinds.append(_FROM_MANIFEST)
        if _FROM_USER in sources:
            kinds.append(_FROM_USER)
        return " and ".join(kinds)


@validation("TESTED")
@dataclass(frozen=True)
class CredibilityPlan:
    """A credibility plan: question, context of use, model risk, and goals and evidence per factor.

    `table` has one row per evidence item, with its factor, the risk level from which it is needed,
    its status, the value found and its source. No column says that a goal is met.

    Validation: TESTED.
    """

    title: str
    question: str
    context_of_use: str
    model_influence: str
    decision_consequence: str
    model_risk: str
    factors: tuple[CredibilityFactor, ...]
    manifests: tuple[str, ...]
    table: pd.DataFrame = field(compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the plan as a JSON-serialisable dict.

        Validation: TESTED.
        """
        return {
            "title": self.title,
            "question": self.question,
            "context_of_use": self.context_of_use,
            "model_influence": self.model_influence,
            "decision_consequence": self.decision_consequence,
            "model_risk": self.model_risk,
            "risk_matrix": {f"{i}|{c}": r for (i, c), r in MODEL_RISK_MATRIX.items()},
            "manifests": list(self.manifests),
            "factors": [
                {
                    "key": f.key,
                    "group": f.group,
                    "name": f.name,
                    "covers": f.covers,
                    "goal": list(f.goal),
                    "evidence": [
                        {
                            "key": key,
                            "needed_from": level,
                            "need": need,
                            "status": f.status(key),
                            "found": [
                                {"value": e.value, "sources": list(e.sources)} for e in f.evidence if e.key == key
                            ],
                        }
                        for key, level, need in f.needed
                    ],
                }
                for f in self.factors
            ],
            "citations": list(CREDIBILITY_CITATIONS),
            "disclaimer": CREDIBILITY_DISCLAIMER,
        }

    def to_markdown(self) -> str:
        """Return the plan as a Markdown document with every factor, its goal and its evidence.

        Validation: TESTED.
        """
        lines = [f"# {self.title}", "", f"> {CREDIBILITY_DISCLAIMER}", ""]
        lines += ["## Question and context of use", ""]
        lines += [f"**Question of interest.** {self.question}", "", f"**Context of use.** {self.context_of_use}", ""]
        lines += [
            "## Model risk",
            "",
            "| model influence | decision consequence | model risk |",
            "|---|---|---|",
            f"| {self.model_influence} | {self.decision_consequence} | {self.model_risk} |",
            "",
            "Illustrative matrix (rows: model influence; columns: decision consequence). "
            "The standard leaves this matrix to the user.",
            "",
            "| influence | " + " | ".join(RISK_LEVELS) + " |",
            "|---|" + "---|" * len(RISK_LEVELS),
        ]
        for inf in RISK_LEVELS:
            lines.append(f"| {inf} | " + " | ".join(MODEL_RISK_MATRIX[(inf, c)] for c in RISK_LEVELS) + " |")
        lines.append("")
        for group in _GROUPS:
            lines += [f"## {group.capitalize()}", ""]
            for f in (x for x in self.factors if x.group == group):
                lines += [f"### {f.name}", "", f"{f.covers}", "", f"Goal at {self.model_risk} model risk:", ""]
                lines += [f"- {g}" for g in f.goal]
                lines += ["", "| evidence | needed from | status | found | source |", "|---|---|---|---|---|"]
                for key, level, need in f.needed:
                    found = [e for e in f.evidence if e.key == key]
                    value = "<br>".join(_cell(e.value) for e in found)
                    source = "<br>".join(_cell("; ".join(e.sources)) for e in found)
                    lines.append(f"| `{key}`: {_cell(need)} | {level} | {f.status(key)} | {value} | {source} |")
                lines.append("")
        lines += ["## Manifests read", ""]
        lines += [f"- {m}" for m in self.manifests] or ["No manifest was given."]
        lines += ["", "## References", ""]
        lines += [f"- {c}" for c in CREDIBILITY_CITATIONS]
        return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _load(item: RunManifest | Mapping[str, Any] | str | Path) -> tuple[RunManifest, str | None]:
    if isinstance(item, RunManifest):
        return item, None
    if isinstance(item, str | Path):
        return RunManifest.read(item), str(item)
    known = set(RunManifest.__dataclass_fields__)
    return RunManifest(**{k: v for k, v in item.items() if k in known}), None


def _label(manifest: RunManifest, path: str | None) -> str:
    label = f"{manifest.kind} manifest sha256 {manifest.sha256()[:12]}, created {manifest.created_utc}"
    return f"{label}, file {path}" if path else label


def _registered(model: str, digest: str) -> str:
    from symphony_dt.models import get_model

    try:
        expected = get_model(model).digests.get("model")
    except (KeyError, ModelIntegrityError):
        return f"{model} is not a verified registered model in this installation"
    if expected is None:
        return f"{model} has no registered model digest"
    word = "equals" if digest == expected else "differs from"
    return f"{word} the digest registered for {model} in this installation"


def _from_manifest(m: RunManifest) -> list[tuple[str, str]]:
    """Return (evidence key, value) pairs for the fields this manifest records."""
    found: list[tuple[str, str]] = [("package_version", f"symphony-dt {m.package_version}")]
    if m.model and m.model_sha256:
        found.append(
            ("model_digest", f"{m.model} source sha256 {m.model_sha256}; {_registered(m.model, m.model_sha256)}")
        )
    if m.data_sha256:
        found.append(("input_digest", f"Stan data sha256 {m.data_sha256}"))
    if m.dataset_fingerprint:
        found.append(("data_fingerprint", f"dataset fingerprint {m.dataset_fingerprint}"))
    gates = m.gates or {}
    if gates:
        parts = []
        if "converged" in gates:
            parts.append(f"converged {gates['converged']}")
        if "max_rhat" in gates:
            parts.append(f"max R-hat {gates['max_rhat']} (C2 verdict {gates.get('meets_c2')})")
        if "min_ess_bulk" in gates:
            parts.append(f"min bulk ESS {gates['min_ess_bulk']} (C3 verdict {gates.get('meets_c3')})")
        ce = gates.get("chain_exclusion")
        if isinstance(ce, Mapping) and "n_retained" in ce and "n_chains" in ce:
            parts.append(f"chains retained {ce['n_retained']} of {ce['n_chains']}")
        if "thresholds" in gates:
            parts.append(f"thresholds {gates['thresholds']}")
        if parts:
            found.append(("convergence_gates", "; ".join(parts)))
        if "divergences" in gates or "max_treedepth_hits" in gates:
            found.append(
                (
                    "sampler_warnings",
                    f"divergences {gates.get('divergences')}; tree depth hits {gates.get('max_treedepth_hits')}",
                )
            )
        overrides = [o for o in [gates.get("override"), *m.overrides] if o]
        if overrides:
            for o in overrides:
                found.append(
                    ("gate_overrides", f"override recorded: reason {o.get('reason')!r}, author {o.get('author')!r}")
                )
        else:
            found.append(("gate_overrides", "no threshold override recorded"))
    spec = m.specification or {}
    if "frozen_sha256" in spec:
        deviation = spec.get("deviation")
        if not deviation:
            dev = "none recorded"
        else:
            reason = deviation.get("reason", deviation) if isinstance(deviation, Mapping) else deviation
            dev = f"recorded: {reason}"
        found.append(
            (
                "frozen_specification",
                f"frozen sha256 {spec['frozen_sha256']}; used sha256 {spec.get('used_sha256')}; deviation {dev}",
            )
        )
    if "targets" in m.outputs and "test_participants" in m.outputs:
        found.append(
            (
                "holdout_counts",
                f"{m.outputs['targets']} held-out targets from {m.outputs['test_participants']} test participants",
            )
        )
    return found


@validation("TESTED")
def credibility_plan(
    question: str,
    context_of_use: str,
    *,
    model_influence: str,
    decision_consequence: str,
    manifests: Sequence[RunManifest | Mapping[str, Any] | str | Path] = (),
    supplied: Mapping[str, str] | None = None,
    title: str = "Model credibility plan",
) -> CredibilityPlan:
    """Build a credibility plan in the style of ASME V&V 40.

    Model risk comes from `model_risk(model_influence, decision_consequence)`. Each factor's goal
    holds the requirements up to that risk. Evidence is filled from the given manifests (objects,
    dicts or JSON paths) where they record it, each citing its manifest. `supplied` maps evidence
    keys to the user's own evidence; an unknown key raises KeyError. The plan states goals and lists
    evidence; it never marks a goal as met.

    Validation: TESTED.
    """
    if not question.strip() or not context_of_use.strip():
        raise ValueError("the question of interest and the context of use must both be stated")
    risk = model_risk(model_influence, decision_consequence)
    user = dict(supplied or {})
    unknown = sorted(set(user) - _ITEM_KEYS)
    if unknown:
        raise KeyError(f"unknown evidence keys {unknown}; known keys are {sorted(_ITEM_KEYS)}")
    collected: dict[str, dict[str, list[str]]] = {}
    labels: list[str] = []
    for item in manifests:
        manifest, path = _load(item)
        label = _label(manifest, path)
        labels.append(label)
        for key, value in _from_manifest(manifest):
            sources = collected.setdefault(key, {}).setdefault(value, [])
            if label not in sources:
                sources.append(label)
    for key, value in user.items():
        collected.setdefault(key, {}).setdefault(value, []).append(_FROM_USER)
    rank = RISK_LEVELS.index(risk)
    factors = []
    rows = []
    for f in _FACTORS:
        items = [i for i in f.items if RISK_LEVELS.index(i.needed_from) <= rank or i.key in collected]
        evidence = tuple(
            CredibilityEvidence(i.key, value, tuple(src))
            for i in items
            for value, src in collected.get(i.key, {}).items()
        )
        factor = CredibilityFactor(
            key=f.key,
            group=f.group,
            name=f.name,
            covers=f.covers,
            goal=f.goals[: rank + 1],
            needed=tuple((i.key, i.needed_from, i.need) for i in items),
            evidence=evidence,
        )
        factors.append(factor)
        for i in items:
            found = [e for e in evidence if e.key == i.key]
            rows.append(
                {
                    "group": f.group,
                    "factor": f.key,
                    "key": i.key,
                    "needed_from": i.needed_from,
                    "need": i.need,
                    "status": factor.status(i.key),
                    "found": " | ".join(e.value for e in found),
                    "source": " | ".join("; ".join(e.sources) for e in found),
                }
            )
    return CredibilityPlan(
        title=title,
        question=question,
        context_of_use=context_of_use,
        model_influence=model_influence,
        decision_consequence=decision_consequence,
        model_risk=risk,
        factors=tuple(factors),
        manifests=tuple(labels),
        table=pd.DataFrame(
            rows, columns=["group", "factor", "key", "needed_from", "need", "status", "found", "source"]
        ),
    )
