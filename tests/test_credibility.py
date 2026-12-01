"""Credibility plan in the style of ASME V&V 40: risk matrix, goals, evidence from manifests, Markdown."""

from __future__ import annotations

import json

import pytest

from symphony_dt.governance import (
    CREDIBILITY_CITATIONS,
    CREDIBILITY_DISCLAIMER,
    MODEL_RISK_MATRIX,
    RISK_LEVELS,
    CredibilityPlan,
    RunManifest,
    credibility_plan,
    model_risk,
)
from symphony_dt.models import pd_v2

Q = "Will this participant's MDS-UPDRS Part III exceed 40 within four years?"
COU = "A research forecast reviewed beside clinical judgement in a study cohort."
STATUSES = {"to be supplied", "found in manifest", "supplied by the user", "found in manifest and supplied by the user"}


def _plan(influence: str = "medium", consequence: str = "medium", **kw: object) -> CredibilityPlan:
    return credibility_plan(Q, COU, model_influence=influence, decision_consequence=consequence, **kw)  # type: ignore[arg-type]


def _row(plan: CredibilityPlan, key: str) -> dict[str, str]:
    rows = plan.table[plan.table["key"] == key]
    assert len(rows) == 1, key
    return dict(rows.iloc[0])


# The matrix written out by hand, cell by cell: (influence, consequence) -> model risk.
BY_HAND = [
    ("low", "low", "low"),
    ("low", "medium", "low"),
    ("low", "high", "medium"),
    ("medium", "low", "low"),
    ("medium", "medium", "medium"),
    ("medium", "high", "high"),
    ("high", "low", "medium"),
    ("high", "medium", "high"),
    ("high", "high", "high"),
]


@pytest.mark.parametrize(("influence", "consequence", "risk"), BY_HAND)
def test_risk_matrix_every_cell(influence, consequence, risk):
    assert model_risk(influence, consequence) == risk
    assert _plan(influence, consequence).model_risk == risk


def test_risk_matrix_is_complete_and_monotone():
    assert len(MODEL_RISK_MATRIX) == 9 == len(BY_HAND)
    rank = {lvl: i for i, lvl in enumerate(RISK_LEVELS)}
    for i in RISK_LEVELS:
        for c in RISK_LEVELS:
            for i2 in RISK_LEVELS[rank[i] :]:
                assert rank[model_risk(i2, c)] >= rank[model_risk(i, c)]
            for c2 in RISK_LEVELS[rank[c] :]:
                assert rank[model_risk(i, c2)] >= rank[model_risk(i, c)]


@pytest.mark.parametrize(("influence", "consequence"), [("Low", "low"), ("low", "very high"), ("", "high"), ("2", "1")])
def test_unknown_levels_raise(influence, consequence):
    with pytest.raises(ValueError, match="must be one of"):
        model_risk(influence, consequence)
    with pytest.raises(ValueError, match="must be one of"):
        _plan(influence, consequence)


def test_question_and_context_are_required():
    with pytest.raises(ValueError, match="question"):
        credibility_plan(" ", COU, model_influence="low", decision_consequence="low")
    with pytest.raises(ValueError, match="context of use"):
        credibility_plan(Q, "", model_influence="low", decision_consequence="low")


def test_goals_and_needed_evidence_rise_with_model_risk():
    low, medium, high = _plan("low", "low"), _plan("medium", "medium"), _plan("high", "high")
    assert [p.model_risk for p in (low, medium, high)] == list(RISK_LEVELS)
    for f_low, f_med, f_high in zip(low.factors, medium.factors, high.factors, strict=True):
        assert (len(f_low.goal), len(f_med.goal), len(f_high.goal)) == (1, 2, 3)
        # Each higher goal keeps every lower requirement and adds one.
        assert f_med.goal[:1] == f_low.goal and f_high.goal[:2] == f_med.goal
        keys = [{k for k, _, _ in f.needed} for f in (f_low, f_med, f_high)]
        assert keys[0] <= keys[1] <= keys[2] and keys[0] < keys[2]
    assert len(low.table) < len(medium.table) < len(high.table)
    assert set(high.table["needed_from"]) == set(RISK_LEVELS)
    assert set(low.table["needed_from"]) == {"low"}


def test_factor_grouping_follows_the_standard():
    plan = _plan("high", "high")
    groups = {f.key: f.group for f in plan.factors}
    assert groups == {
        "code_verification": "verification",
        "calculation_verification": "verification",
        "model_form": "validation",
        "model_inputs": "validation",
        "comparator": "validation",
        "assessment_of_agreement": "validation",
        "applicability": "applicability",
    }


def _manifests() -> list[RunManifest]:
    fit = RunManifest.create(
        "fit",
        model="pd_v2",
        model_sha256=pd_v2.MODEL_SHA256,
        data_sha256="d" * 64,
        dataset_fingerprint="f" * 64,
        gates={
            "converged": True,
            "max_rhat": 1.004,
            "meets_c2": True,
            "min_ess_bulk": 812.0,
            "meets_c3": True,
            "chain_exclusion": {"n_chains": 4, "n_retained": 4},
            "divergences": 3,
            "max_treedepth_hits": 0,
            "thresholds": {"c2_max_rhat": 1.01},
            "override": None,
        },
    )
    split = RunManifest.create("study:split", model="pd_v2", outputs={"targets": 120, "test_participants": 30})
    evaluate = RunManifest.create(
        "study:evaluate",
        model="pd_v2",
        specification={"frozen_sha256": "a" * 64, "used_sha256": "a" * 64, "deviation": None},
    )
    return [fit, split, evaluate]


def test_evidence_is_filled_from_manifests_and_cites_them():
    fit, split, evaluate = _manifests()
    plan = _plan("high", "high", manifests=[fit, split, evaluate])
    tag = {m.kind: f"{m.kind} manifest sha256 {m.sha256()[:12]}" for m in (fit, split, evaluate)}
    assert len(plan.manifests) == 3 and all(any(t in m for m in plan.manifests) for t in tag.values())

    row = _row(plan, "model_digest")
    assert row["status"] == "found in manifest"
    assert pd_v2.MODEL_SHA256 in row["found"] and "equals the digest registered for pd_v2" in row["found"]
    assert tag["fit"] in row["source"]

    row = _row(plan, "convergence_gates")
    assert "converged True" in row["found"] and "max R-hat 1.004" in row["found"]
    assert "min bulk ESS 812.0" in row["found"] and "chains retained 4 of 4" in row["found"]
    assert tag["fit"] in row["source"]
    assert "divergences 3" in _row(plan, "sampler_warnings")["found"]
    assert _row(plan, "gate_overrides")["found"] == "no threshold override recorded"

    assert "d" * 64 in _row(plan, "input_digest")["found"]
    assert "f" * 64 in _row(plan, "data_fingerprint")["found"]
    row = _row(plan, "holdout_counts")
    assert row["found"] == "120 held-out targets from 30 test participants" and tag["study:split"] in row["source"]
    row = _row(plan, "frozen_specification")
    assert "a" * 64 in row["found"] and "deviation none recorded" in row["found"]
    assert tag["study:evaluate"] in row["source"]

    # The package version is the same in all three manifests: one value, three sources.
    row = _row(plan, "package_version")
    assert row["found"].startswith("symphony-dt ") and row["source"].count("manifest sha256") == 3


def test_evidence_no_manifest_records_stays_to_be_supplied():
    plan = _plan("high", "high", manifests=_manifests())
    for key in ("sbc", "scores", "cohorts", "model_card", "sha_gate", "test_suite", "external_cohort", "context_gap"):
        row = _row(plan, key)
        assert row["status"] == "to be supplied" and row["found"] == "" and row["source"] == ""
    assert set(plan.table["status"]) <= STATUSES
    assert not plan.table["status"].str.contains("met").any()


def test_without_manifests_everything_is_to_be_supplied():
    plan = _plan("high", "high")
    assert set(plan.table["status"]) == {"to be supplied"} and plan.manifests == ()
    assert "No manifest was given." in plan.to_markdown()


def test_mismatched_and_unregistered_model_digests_are_reported_as_found():
    wrong = RunManifest.create("fit", model="pd_v2", model_sha256="0" * 64)
    other = RunManifest.create("fit", model="not_registered", model_sha256="1" * 64)
    plan = _plan("low", "low", manifests=[wrong, other])
    found = _row(plan, "model_digest")["found"]
    assert "differs from the digest registered for pd_v2" in found
    assert "not_registered is not a verified registered model" in found


def test_overrides_and_deviations_are_recorded():
    override = {"reason": "short pilot run", "author": "analyst", "thresholds": {}}
    m = RunManifest.create(
        "study:gates",
        gates={"converged": False, "override": override},
        overrides=[override],
        specification={"frozen_sha256": "a" * 64, "used_sha256": "b" * 64, "deviation": {"reason": "new window"}},
    )
    plan = _plan("low", "low", manifests=[m])
    row = _row(plan, "gate_overrides")
    # The same override appears in gates and overrides; it is listed once.
    assert row["found"] == "override recorded: reason 'short pilot run', author 'analyst'"
    assert "deviation recorded: new window" in _row(plan, "frozen_specification")["found"]
    # These gates record no divergence count, so none is claimed.
    assert _row(plan, "sampler_warnings")["status"] == "to be supplied"


def test_manifests_from_files_and_dicts(tmp_path):
    fit = _manifests()[0]
    path = fit.write(tmp_path / "fit_manifest.json")
    plan = _plan("low", "low", manifests=[path, fit.to_dict()])
    assert any(str(path) in m for m in plan.manifests)
    row = _row(plan, "model_digest")
    assert row["source"].count("manifest sha256") == 2


def test_user_supplied_evidence():
    plan = _plan("low", "high", supplied={"sbc": "sbc_report.json: passed under Bonferroni"})
    # sbc is needed only at high risk, but supplied evidence is always listed.
    assert plan.model_risk == "medium"
    row = _row(plan, "sbc")
    assert row["status"] == "supplied by the user" and row["needed_from"] == "high"
    plan = _plan("low", "low", manifests=_manifests()[:1], supplied={"model_digest": "checked by hand"})
    assert _row(plan, "model_digest")["status"] == "found in manifest and supplied by the user"
    with pytest.raises(KeyError, match="unknown evidence keys"):
        _plan(supplied={"not_a_key": "x"})


def test_markdown_holds_every_factor_and_the_disclaimer():
    plan = _plan("high", "high", manifests=_manifests())
    md = plan.to_markdown()
    for name in (
        "Code verification",
        "Calculation verification",
        "Model form",
        "Model inputs",
        "Comparator",
        "Assessment of agreement",
        "Applicability",
    ):
        assert f"### {name}" in md
    for heading in ("## Verification", "## Validation", "## Applicability", "## Model risk", "## Manifests read"):
        assert heading in md
    assert CREDIBILITY_DISCLAIMER in md and "illustrative mapping" in md
    assert "no claim that any context of use is supported" in md and "no deployment claim" in md
    assert all(c in md for c in CREDIBILITY_CITATIONS)
    assert Q in md and COU in md
    for key in plan.table["key"]:
        assert f"`{key}`" in md
    # The illustrative matrix is printed: high influence row reads medium, high, high.
    assert "| high | medium | high | high |" in md


def test_to_dict_is_json_serialisable():
    plan = _plan("medium", "high", manifests=_manifests())
    d = json.loads(json.dumps(plan.to_dict()))
    assert d["model_risk"] == "high" and len(d["factors"]) == 7
    assert d["risk_matrix"]["high|low"] == "medium"
    assert d["disclaimer"] == CREDIBILITY_DISCLAIMER
    statuses = {e["status"] for f in d["factors"] for e in f["evidence"]}
    assert statuses <= STATUSES
