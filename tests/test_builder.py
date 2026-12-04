"""Model builder: the pd_v2 design rebuilds pd_v2, designs are checked, and built models are registered."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from symphony_dt.errors import ModelIntegrityError
from symphony_dt.models import _REGISTRY as REGISTRY
from symphony_dt.models import (
    DEFAULT_PRIORS,
    Domain,
    Instrument,
    ModelDesign,
    build_model,
    generate_stan,
    get_model,
    list_models,
    load_design,
    model_card,
    pd_v2,
    pd_v2_design,
)


def _block(text: str, name: str) -> str:
    """Return the body of a top-level Stan block, comments removed."""
    text = re.sub(r"//[^\n]*", "", text)
    start = re.search(rf"(?m)^{name}\s*\{{", text)
    assert start is not None, name
    depth, i = 1, start.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[start.end() : i - 1]


def _statements(text: str, name: str) -> list[str]:
    body = _block(text, name)
    return [re.sub(r"\s+", "", s) for s in body.split(";") if s.strip()]


def _two_domain() -> ModelDesign:
    return ModelDesign(
        name="two_domain",
        domains=(Domain("motor", "M"), Domain("cognitive", "C")),
        instruments=(
            Instrument("updrs3", "M"),
            Instrument("moca", "C", "decreasing"),
            Instrument("scopa_aut", "M"),
            Instrument("sniff", "M", "decreasing"),
        ),
        coupling=("CM",),
        n_covariates=2,
    )


@pytest.fixture
def registry():
    before = set(REGISTRY)
    yield
    for name in set(REGISTRY) - before:
        del REGISTRY[name]


FROZEN = (pd_v2.HERE / "model.stan").read_text()


@pytest.mark.parametrize("block", ["data", "parameters"])
def test_pd_v2_design_declares_the_same_data_and_parameters(block):
    assert _statements(generate_stan(pd_v2_design()), block) == _statements(FROZEN, block)


def test_pd_v2_design_has_the_same_priors_and_coupling_pattern():
    built = generate_stan(pd_v2_design())
    priors = sorted(s for s in _statements(built, "model") if "~" in s)
    assert priors == sorted(s for s in _statements(FROZEN, "model") if "~" in s)
    assert len(priors) == 19
    fill = sorted(s for s in _statements(built, "transformed parameters") if s.startswith("C["))
    assert fill == sorted(s for s in _statements(FROZEN, "transformed parameters") if s.startswith("C["))
    assert "Structural zeros of the coupling matrix: MC, MN, NC." in built


def test_shipped_design_file_matches_the_frozen_constants():
    design = pd_v2_design()
    assert [i.name for i in design.instruments] == ["updrs3", "moca", "scopa_aut"]
    assert [i.direction for i in design.instruments] == ["increasing", "decreasing", "increasing"]
    assert [name for _, _, name in design.coupling_cells] == ["c_MM", "c_CM", "c_CC", "c_CN", "c_NM", "c_NN"]
    assert design.medication == "updrs3" and dict(design.priors) == dict(DEFAULT_PRIORS)


def test_another_design_sets_dimensions_map_and_coupling():
    text = generate_stan(_two_domain())
    assert "vector[2] mu_r;" in text and "matrix[2, 2] Gamma;" in text and "matrix[2, 2] dmat" not in text
    assert "matrix[2, N] dmat;" in text and "upper=4> obs_k;" in text
    assert "array[4] int inst_domain = {1, 2, 1, 1};" in text
    assert "array[4] int inst_decreasing = {0, 1, 0, 1};" in text
    assert _statements(text, "transformed parameters").count("C[2,1]=c_CM") == 1
    assert "real c_CM;" in text and "c_MM" not in text
    assert "lambda_ledd" not in text and "Structural zeros of the coupling matrix: MM, MC, CC." in text


def test_generation_is_deterministic_and_priors_enter_the_text():
    design = _two_domain()
    assert generate_stan(design) == generate_stan(_two_domain())
    wider = ModelDesign.from_mapping({**design.to_mapping(), "priors": {"coupling_sd": 0.5}})
    assert "c_CM ~ normal(0, 0.5);" in generate_stan(wider)
    assert "c_CM ~ normal(0, 0.25);" in generate_stan(design)
    assert wider.digest() != design.digest()
    relabelled = ModelDesign.from_mapping({**design.to_mapping(), "description": "other words"})
    assert relabelled.digest() == design.digest()


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "design.yaml"
    path.write_text(_two_domain().to_yaml())
    assert load_design(path) == _two_domain()
    path.write_text("- just a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_design(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "Two"}, "lower case"),
        ({"domains": []}, "at least one domain"),
        ({"domains": [{"name": "motor", "code": "MM"}]}, "one upper case letter"),
        ({"domains": [{"name": "motor", "code": "M"}, {"name": "other", "code": "M"}]}, "more than once"),
        ({"instruments": []}, "at least one instrument"),
        ({"instruments": [{"name": "updrs3", "domain": "X"}]}, "unknown domain"),
        ({"instruments": [{"name": "updrs3", "domain": "M", "direction": "up"}]}, "direction"),
        ({"instruments": [{"name": "updrs3", "domain": "M"}]}, "read by no instrument"),
        ({"coupling": ["MX"]}, "two domain codes"),
        ({"coupling": ["CM", "CM"]}, "more than once"),
        ({"n_covariates": -1}, "negative"),
        ({"medication": "dat"}, "not an instrument"),
        ({"priors": {"tau": 1.0}}, "unknown prior"),
        ({"priors": {"kappa_sd": 0.0}}, "positive"),
        ({"colour": "red"}, "unknown design fields"),
    ],
)
def test_bad_designs_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        ModelDesign.from_mapping({**_two_domain().to_mapping(), **change})


def test_missing_field_is_named():
    data = _two_domain().to_mapping()
    del data["instruments"]
    with pytest.raises(ValueError, match="instruments"):
        ModelDesign.from_mapping(data)


def test_build_registers_a_fingerprinted_experimental_model(tmp_path, registry):
    spec = build_model(_two_domain(), tmp_path)
    assert "two_domain" in list_models() and get_model("two_domain") is spec
    program = tmp_path / "two_domain" / "model.stan"
    digest = hashlib.sha256(program.read_bytes()).hexdigest()
    assert spec.digests == {"model": digest} and spec.validation == "EXPERIMENTAL"
    card = model_card("two_domain")
    assert "EXPERIMENTAL" in card and digest in card and _two_domain().digest() in card
    assert load_design(tmp_path / "two_domain" / "design.yaml") == _two_domain()
    program.write_text(program.read_text() + "\n")
    with pytest.raises(ModelIntegrityError):
        get_model("two_domain")


def test_build_refuses_overwrites_and_shipped_names(tmp_path, registry):
    build_model(_two_domain(), tmp_path)
    with pytest.raises(ValueError, match="already registered"):
        build_model(_two_domain(), tmp_path)
    other = ModelDesign.from_mapping({**_two_domain().to_mapping(), "coupling": ["MC"]})
    with pytest.raises(FileExistsError):
        build_model(other, tmp_path, register=False)
    spec = build_model(other, tmp_path, replace=True)
    assert "c_MC" in spec.program().read_text() and get_model("two_domain") is spec
    for name in ("pd_v2", "pd_kf"):
        with pytest.raises(ValueError, match="shipped model"):
            build_model(ModelDesign.from_mapping({**_two_domain().to_mapping(), "name": name}), tmp_path)
    unregistered = build_model(
        ModelDesign.from_mapping({**_two_domain().to_mapping(), "name": "loose"}), tmp_path, register=False
    )
    assert unregistered.name == "loose" and "loose" not in list_models()


def test_pd_v2_is_untouched():
    assert pd_v2.verify()["model.stan"] == pd_v2.MODEL_SHA256
    assert get_model("pd_v2").validation == "VALIDATED"


# Slow: compile and compare log densities with Stan itself.


def _log_prob(model, data: dict, params: dict, path) -> tuple[float, np.ndarray]:
    path.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in data.items()}))
    out = model.log_prob(params=params, data=str(path), jacobian=True, sig_figs=15)
    return float(out["lp__"].iloc[0]), out.iloc[0, 1:].to_numpy(float)


def _truth(n: int = 8, seed: int = 3):
    from symphony_dt.data import simulate_cohort

    cohort = simulate_cohort(n, seed=seed)
    params = {k: np.asarray(v) for k, v in cohort.theta.items()}
    params.update({k: np.asarray(cohort.latents[k]) for k in ("s0", "b_raw", "eps")})
    return dict(cohort.stan_data.data), params


SWITCHES = [
    {},
    {"censored": [1, 1, 1]},
    {"state_dependent_sigma": 1, "sigma_xbar": [0.3, 0.4, 0.5]},
    {"ledd_in_mu_U": 0},
    {"prior_only": 1},
]


@pytest.mark.slow
def test_rebuilt_pd_v2_has_the_frozen_log_density_and_gradient(tmp_path, registry):
    from symphony_dt.models import compile_model

    build_model(pd_v2_design(), tmp_path / "models")
    frozen, built = compile_model("pd_v2"), compile_model("pd_v2_built")
    data, params = _truth()
    plain = {k: v.tolist() for k, v in params.items()}
    for j, switch in enumerate(SWITCHES):
        lp0, g0 = _log_prob(frozen, {**data, **switch}, plain, tmp_path / f"a{j}.json")
        lp1, g1 = _log_prob(built, {**data, **switch}, plain, tmp_path / f"b{j}.json")
        assert lp1 == pytest.approx(lp0, rel=1e-12, abs=1e-9)
        np.testing.assert_allclose(g1, g0, rtol=1e-10, atol=1e-9)


@pytest.mark.slow
def test_relabelled_domains_give_the_same_model(tmp_path, registry):
    """Listing the domains in another order permutes the rows of every domain parameter, nothing else."""
    from symphony_dt.models import compile_model

    base = pd_v2_design().to_mapping()
    order = [1, 2, 0]  # cognitive, autonomic, motor
    base.update(name="pd_v2_relabelled", domains=[base["domains"][j] for j in order])
    build_model(ModelDesign.from_mapping(base), tmp_path / "models")
    frozen, built = compile_model("pd_v2"), compile_model("pd_v2_relabelled")
    data, params = _truth(seed=5)
    moved = dict(params)
    for key in ("mu_r", "sigma_r", "sigma_xi", "Gamma", "Amat", "s0", "b_raw", "eps"):
        moved[key] = params[key][order]
    lp0, _ = _log_prob(frozen, data, {k: v.tolist() for k, v in params.items()}, tmp_path / "a.json")
    lp1, _ = _log_prob(built, data, {k: v.tolist() for k, v in moved.items()}, tmp_path / "b.json")
    assert lp1 == pytest.approx(lp0, rel=1e-9)
