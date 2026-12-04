"""Declarative model builder: generate, fingerprint and register a Stan program from a design file.

A design names the latent domains, the instruments that read them, the direction of each reading
and the coupling between domains. `generate_stan` turns it into a population program of the pd_v2
family. The latent process, priors and observation densities follow pd_v2; only the dimensions,
the instrument map and the coupling pattern change. `build_model` writes the program, the design
and a model card, takes the sha256 of the program and registers it beside pd_v2.

The design of pd_v2 itself is shipped as `designs/pd_v2.yaml`. Its generated program has the same
data block, the same parameters and the same priors as the frozen file, and the tests check that
both give the same log density. pd_v2 is never replaced or edited.

A built model is a research model. It is labelled EXPERIMENTAL and carries no validation of its
own. Results from it are associational, with no causal, treatment or deployment claim.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from symphony_dt.labels import validation

__all__ = [
    "DEFAULT_PRIORS",
    "DESIGNS",
    "Domain",
    "Instrument",
    "ModelDesign",
    "build_model",
    "generate_stan",
    "load_design",
    "pd_v2_design",
]

#: Folder of the shipped example designs.
DESIGNS = Path(__file__).resolve().parent / "designs"

#: Prior scales of the pd_v2 program, which a design may override one by one.
DEFAULT_PRIORS: Mapping[str, float] = {
    "gamma_sd": 0.5,
    "pathway_sd": 0.25,
    "coupling_sd": 0.25,
    "sigma_r_sd": 0.5,
    "sigma_xi_sd": 0.15,
    "b_log_sd": 0.5,
    "sigma_obs_scale": 0.1,
    "kappa_sd": 0.5,
    "medication_sd": 0.5,
}

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_CODE = re.compile(r"^[A-Z]$")
_DIRECTIONS = ("increasing", "decreasing")


@validation("TESTED")
@dataclass(frozen=True)
class Domain:
    """One latent domain: a lower-case name and a one-letter code used in coupling names.

    Validation: TESTED.
    """

    name: str
    code: str


@validation("TESTED")
@dataclass(frozen=True)
class Instrument:
    """One instrument: the domain it reads and whether its score rises or falls with severity.

    Validation: TESTED.
    """

    name: str
    domain: str
    direction: str = "increasing"


@validation("TESTED")
@dataclass(frozen=True)
class ModelDesign:
    """A model design: domains, instruments, coupling, covariates and prior scales.

    `coupling` lists the free entries of the coupling matrix as two codes, the affected domain then
    the driving domain. "CM" lets the motor state drive the cognitive rate and becomes the
    parameter `c_CM`. Every other entry is a structural zero. `medication` names the instrument whose
    observation mean takes the medication term, or is None for no such term. `n_covariates` is the
    number of rows of the covariate matrix `dmat`.

    Validation: TESTED.
    """

    name: str
    domains: tuple[Domain, ...]
    instruments: tuple[Instrument, ...]
    coupling: tuple[str, ...]
    n_covariates: int = 3
    medication: str | None = None
    priors: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_PRIORS))
    description: str = ""

    def __post_init__(self) -> None:
        """Check the design; every problem raises ValueError naming the field."""
        if not _NAME.match(self.name):
            raise ValueError(f"name {self.name!r} must be lower case letters, digits and underscores")
        if not self.domains:
            raise ValueError("a design needs at least one domain")
        codes = [d.code for d in self.domains]
        for d in self.domains:
            if not _NAME.match(d.name):
                raise ValueError(f"domain name {d.name!r} must be lower case letters, digits and underscores")
            if not _CODE.match(d.code):
                raise ValueError(f"domain code {d.code!r} must be one upper case letter")
        _unique("domain code", codes)
        _unique("domain name", [d.name for d in self.domains])
        if not self.instruments:
            raise ValueError("a design needs at least one instrument")
        for inst in self.instruments:
            if not _NAME.match(inst.name):
                raise ValueError(f"instrument name {inst.name!r} must be lower case letters, digits and underscores")
            if inst.domain not in codes:
                raise ValueError(f"instrument {inst.name!r} reads unknown domain {inst.domain!r}")
            if inst.direction not in _DIRECTIONS:
                raise ValueError(f"instrument {inst.name!r} direction must be one of {_DIRECTIONS}")
        _unique("instrument name", [i.name for i in self.instruments])
        unread = [c for c in codes if c not in {i.domain for i in self.instruments}]
        if unread:
            raise ValueError(f"domains {unread} are read by no instrument, so they cannot be identified")
        for entry in self.coupling:
            if len(entry) != 2 or entry[0] not in codes or entry[1] not in codes:
                raise ValueError(f"coupling entry {entry!r} must be two domain codes, affected then driving")
        _unique("coupling entry", list(self.coupling))
        if self.n_covariates < 0:
            raise ValueError("n_covariates must not be negative")
        if self.medication is not None and self.medication not in [i.name for i in self.instruments]:
            raise ValueError(f"medication instrument {self.medication!r} is not an instrument of the design")
        unknown = sorted(set(self.priors) - set(DEFAULT_PRIORS))
        if unknown:
            raise ValueError(f"unknown prior scales {unknown}; choose from {sorted(DEFAULT_PRIORS)}")
        if any(not float(v) > 0 for v in self.priors.values()):
            raise ValueError("every prior scale must be positive")
        object.__setattr__(self, "priors", {k: float(self.priors.get(k, v)) for k, v in DEFAULT_PRIORS.items()})

    @property
    def coupling_cells(self) -> list[tuple[int, int, str]]:
        """Return (row, column, parameter name) of each free coupling entry, one-based, in row order.

        Validation: TESTED.
        """
        index = {d.code: j + 1 for j, d in enumerate(self.domains)}
        cells = [(index[e[0]], index[e[1]], f"c_{e}") for e in self.coupling]
        return sorted(cells)

    def prior(self, key: str) -> float:
        """Return a prior scale, from the design when set and from pd_v2 otherwise.

        Validation: TESTED.
        """
        return float(self.priors[key])

    def to_mapping(self) -> dict[str, Any]:
        """Return the design as plain data, the form `load_design` reads.

        Validation: TESTED.
        """
        return {
            "name": self.name,
            "description": self.description,
            "domains": [{"name": d.name, "code": d.code} for d in self.domains],
            "instruments": [{"name": i.name, "domain": i.domain, "direction": i.direction} for i in self.instruments],
            "coupling": list(self.coupling),
            "n_covariates": self.n_covariates,
            "medication": self.medication,
            "priors": dict(self.priors),
        }

    def to_yaml(self) -> str:
        """Return the design as YAML text.

        Validation: TESTED.
        """
        return yaml.safe_dump(self.to_mapping(), sort_keys=False)

    def digest(self) -> str:
        """Return the sha256 of the design in canonical JSON, so two equal designs share it.

        Validation: TESTED.
        """
        canon = self.to_mapping()
        canon.pop("description")
        return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ModelDesign:
        """Build a design from plain data, such as a parsed YAML file.

        Validation: TESTED.
        """
        allowed = {"name", "description", "domains", "instruments", "coupling", "n_covariates", "medication", "priors"}
        extra = sorted(set(data) - allowed)
        if extra:
            raise ValueError(f"unknown design fields {extra}")
        for key in ("name", "domains", "instruments"):
            if key not in data:
                raise ValueError(f"a design needs the field {key!r}")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description") or ""),
            domains=tuple(Domain(name=str(d["name"]), code=str(d["code"])) for d in data["domains"]),
            instruments=tuple(
                Instrument(
                    name=str(i["name"]), domain=str(i["domain"]), direction=str(i.get("direction", "increasing"))
                )
                for i in data["instruments"]
            ),
            coupling=tuple(str(c) for c in data.get("coupling") or ()),
            n_covariates=int(data.get("n_covariates", 3)),
            medication=None if data.get("medication") is None else str(data["medication"]),
            priors={str(k): float(v) for k, v in (data.get("priors") or {}).items()},
        )


def _unique(what: str, values: Sequence[str]) -> None:
    seen = [v for j, v in enumerate(values) if v in values[:j]]
    if seen:
        raise ValueError(f"{what} {sorted(set(seen))} appears more than once")


@validation("TESTED")
def load_design(path: str | Path) -> ModelDesign:
    """Read a design from a YAML file.

    Validation: TESTED.
    """
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, Mapping):
        raise ValueError(f"{path} does not hold a design mapping")
    return ModelDesign.from_mapping(data)


@validation("TESTED")
def pd_v2_design() -> ModelDesign:
    """Return the design of pd_v2, read from the shipped `designs/pd_v2.yaml`.

    Validation: TESTED.
    """
    return load_design(DESIGNS / "pd_v2.yaml")


def _num(x: float) -> str:
    """Format a prior scale as Stan reads it, without trailing noise."""
    return repr(float(x))


def _ints(values: Sequence[int]) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


@validation("TESTED")
def generate_stan(design: ModelDesign) -> str:
    """Return the Stan population program of a design.

    The output depends on the design only, so one design always gives the same text and digest.
    The data block keeps the pd_v2 names, so a pd_v2 data block fits any design with three
    domains, three instruments and three covariate rows.

    Validation: TESTED.
    """
    D, E, Q = len(design.domains), len(design.instruments), design.n_covariates
    codes = [d.code for d in design.domains]
    inst_domain = [codes.index(i.domain) + 1 for i in design.instruments]
    inst_decreasing = [1 if i.direction == "decreasing" else 0 for i in design.instruments]
    names = [i.name for i in design.instruments]
    med = 0 if design.medication is None else names.index(design.medication) + 1
    cells = design.coupling_cells
    has_med = med > 0
    p = design.prior

    domain_text = ", ".join(f"{j + 1} = {d.name} ({d.code})" for j, d in enumerate(design.domains))
    inst_text = ", ".join(f"{k + 1} = {n}" for k, n in enumerate(names))
    med_arg = ", real lambda_ledd" if has_med else ""
    med_call = " lambda_ledd," if has_med else ""
    med_line = (
        f"        if (ledd_in_mu_U == 1 && k == {med}) linpred += lambda_ledd * obs_ledd[idx];\n" if has_med else ""
    )
    coupling_decl = "".join(f"  real {name};\n" for _, _, name in cells)
    coupling_fill = "".join(f"  C[{r}, {c}] = {name};\n" for r, c, name in cells)
    coupling_prior = "".join(f"  {name} ~ normal(0, {_num(p('coupling_sd'))});\n" for _, _, name in cells)
    zeros = [
        f"{codes[r]}{codes[c]}" for r in range(D) for c in range(D) if (r + 1, c + 1) not in {x[:2] for x in cells}
    ]

    return f"""// {design.name}: a population program of the pd_v2 family, generated from a design.
// Design digest {design.digest()}.
// Regenerate it from the design with symphony_dt.models.builder; do not edit it by hand.
//
// Domains: {domain_text}.
// Instruments: {inst_text}.
// Structural zeros of the coupling matrix: {", ".join(zeros) if zeros else "none"}.
//
// Over a step of length h in years, s(t+h) = s(t) + h * softplus(r + C x(t)) .* xi with
// x = inv_logit(s) and xi lognormal with mean one, so every increment is non-negative.
// Each instrument reads one domain through inv_logit(a + b * s), rising or falling with severity.

functions {{
  real endpoint_log_density(real y, real mu, real sigma, real L, real U, int censored) {{
    if (censored == 0) {{
      return normal_lpdf(y | mu, sigma)
             - log_diff_exp(normal_lcdf(U | mu, sigma), normal_lcdf(L | mu, sigma));
    }}
    if (y >= U) return normal_lccdf(U | mu, sigma);
    if (y <= L) return normal_lcdf(L | mu, sigma);
    return normal_lpdf(y | mu, sigma);
  }}

  real sigma_at(real sigma_k, real kappa_k, real s_k, int state_dependent, real xbar_k) {{
    if (state_dependent == 0) return sigma_k;
    return sigma_k * exp(kappa_k * (inv_logit(s_k) - xbar_k));
  }}

  real partial_sum(array[] int slice_i, int start, int end,
                   array[] int K, array[] int step_start, array[] int obs_start,
                   array[] int obs_count, vector h,
                   array[] int obs_node, array[] int obs_k, vector y,
                   vector obs_ledd,
                   matrix s0, matrix bmat, matrix eps,
                   vector mu_r, matrix Gamma, matrix Amat,
                   matrix dmat, matrix zmat,
                   matrix C, vector sigma_xi,
                   vector a, vector b, vector sigma_obs,
                   vector kappa{med_arg}, vector sigma_xbar,
                   vector Lk, vector Uk,
                   array[] int censored, int state_dependent_sigma, int ledd_in_mu_U,
                   array[] int inst_domain, array[] int inst_decreasing) {{
    real lp = 0;
    for (ii in 1:size(slice_i)) {{
      int i = slice_i[ii];
      int Ki = K[i];
      vector[{D}] r = mu_r + Gamma * dmat[, i] + Amat * zmat[, i] + bmat[, i];
      matrix[{D}, Ki + 1] s;

      s[, 1] = s0[, i];
      for (kk in 1:Ki) {{
        real dt = h[step_start[i] + kk];
        real rdt = sqrt(dt);
        vector[{D}] x = inv_logit(s[, kk]);
        vector[{D}] inc;
        for (j in 1:{D}) {{
          real drive = log1p_exp(r[j] + dot_product(C[j], x));
          real xi = exp(-0.5 * dt * square(sigma_xi[j])
                        + rdt * sigma_xi[j] * eps[j, step_start[i] + kk]);
          inc[j] = dt * drive * xi;
        }}
        s[, kk + 1] = s[, kk] + inc;
      }}

      for (oo in 1:obs_count[i]) {{
        int idx = obs_start[i] + oo;
        int k = obs_k[idx];
        real s_k = s[inst_domain[k], obs_node[idx]];
        real linpred = a[k] + b[k] * s_k;
        real mu;
        real hlink;
{med_line}        hlink = inv_logit(linpred);
        if (inst_decreasing[k] == 1) {{
          mu = Lk[k] + (Uk[k] - Lk[k]) * (1 - hlink);
        }} else {{
          mu = Lk[k] + (Uk[k] - Lk[k]) * hlink;
        }}
        lp += endpoint_log_density(
          y[idx], mu,
          sigma_at(sigma_obs[k], kappa[k], s_k, state_dependent_sigma, sigma_xbar[k]),
          Lk[k], Uk[k], censored[k]
        );
      }}
    }}
    return lp;
  }}
}}

data {{
  int<lower=1> N;
  int<lower=0> P;
  int<lower=1> n_steps;
  int<lower=1> n_obs;
  array[N] int<lower=0> K;
  array[N] int<lower=0> step_start;
  array[N] int<lower=0> obs_start;
  array[N] int<lower=0> obs_count;
  vector<lower=0>[n_steps] h;
  array[n_obs] int<lower=1> obs_node;
  array[n_obs] int<lower=1, upper={E}> obs_k;
  vector[n_obs] y;
  vector[n_obs] obs_ledd;
  matrix[{Q}, N] dmat;
  matrix[P, N] zmat;
  vector[{E}] Lk;
  vector[{E}] Uk;
  real mu_r_prior_mean;
  real<lower=0> mu_r_prior_sd;
  vector[{E}] a_prior_mean;
  real<lower=0> a_prior_sd;
  int<lower=0, upper=1> prior_only;
  int<lower=1> grainsize;
  array[{E}] int<lower=0, upper=1> censored;
  int<lower=0, upper=1> state_dependent_sigma;
  vector<lower=0, upper=1>[{E}] sigma_xbar;
  int<lower=0, upper=1> ledd_in_mu_U;
}}

transformed data {{
  array[N] int pid;
  array[{E}] int inst_domain = {_ints(inst_domain)};
  array[{E}] int inst_decreasing = {_ints(inst_decreasing)};
  for (i in 1:N) pid[i] = i;
}}

parameters {{
  vector[{D}] mu_r;
  matrix[{D}, {Q}] Gamma;
  matrix[{D}, P] Amat;

{coupling_decl}
  vector<lower=0>[{D}] sigma_r;
  vector<lower=0>[{D}] sigma_xi;

  vector[{E}] a;
  vector<lower=0>[{E}] b;
  vector<lower=0>[{E}] sigma_obs;

  vector[{E}] kappa;
{"  real lambda_ledd;" + chr(10) if has_med else ""}
  matrix[{D}, N] s0;
  matrix[{D}, N] b_raw;
  matrix[{D}, n_steps] eps;
}}

transformed parameters {{
  matrix[{D}, {D}] C = rep_matrix(0, {D}, {D});
  matrix[{D}, N] bmat;

{coupling_fill}
  for (j in 1:{D}) bmat[j] = sigma_r[j] * b_raw[j];
}}

model {{
  mu_r ~ normal(mu_r_prior_mean, mu_r_prior_sd);
  to_vector(Gamma) ~ normal(0, {_num(p("gamma_sd"))});
  if (P > 0) to_vector(Amat) ~ normal(0, {_num(p("pathway_sd"))});

{coupling_prior}
  sigma_r ~ normal(0, {_num(p("sigma_r_sd"))});
  sigma_xi ~ normal(0, {_num(p("sigma_xi_sd"))});

  a ~ normal(a_prior_mean, a_prior_sd);
  b ~ lognormal(0, {_num(p("b_log_sd"))});
  for (k in 1:{E}) sigma_obs[k] ~ normal(0, {_num(p("sigma_obs_scale"))} * (Uk[k] - Lk[k]));

  kappa ~ normal(0, {_num(p("kappa_sd"))});
{f"  lambda_ledd ~ normal(0, {_num(p('medication_sd'))});" + chr(10) if has_med else ""}
  to_vector(s0) ~ std_normal();
  to_vector(b_raw) ~ std_normal();
  to_vector(eps) ~ std_normal();

  if (prior_only == 0) {{
    target += reduce_sum_static(partial_sum, pid, grainsize,
                         K, step_start, obs_start, obs_count, h,
                         obs_node, obs_k, y, obs_ledd,
                         s0, bmat, eps,
                         mu_r, Gamma, Amat, dmat, zmat,
                         C, sigma_xi, a, b, sigma_obs,
                         kappa,{med_call} sigma_xbar, Lk, Uk,
                         censored, state_dependent_sigma, ledd_in_mu_U,
                         inst_domain, inst_decreasing);
  }}
}}
"""


def _card(design: ModelDesign, digest: str) -> str:
    doms = "\n".join(f"| {d.code} | {d.name} |" for d in design.domains)
    insts = "\n".join(f"| {i.name} | {i.domain} | {i.direction} |" for i in design.instruments)
    coupling = ", ".join(f"`c_{e}`" for e in design.coupling) or "none"
    med = f"`{design.medication}`" if design.medication else "none"
    priors = "\n".join(f"| {k} | {design.prior(k):g} |" for k in DEFAULT_PRIORS)
    about = f"\n{design.description}\n" if design.description else ""
    return f"""# Model card: {design.name}

**Status: EXPERIMENTAL.** This model was generated from a design by the symphony-dt model builder.
It has not been fitted to, or validated on, any clinical cohort. pd_v2 remains the model of record.
{about}
## Intended use

Research on alternative structures in the pd_v2 family. Scope is associational, with no causal,
treatment or deployment claim.

## Structure

Latent domains:

| code | domain |
|---|---|
{doms}

Instruments:

| instrument | domain | direction |
|---|---|---|
{insts}

Free coupling entries, affected domain then driving domain: {coupling}. Every other entry is zero.
Medication term in the observation mean of: {med}. Covariate rows: {design.n_covariates}.

## Priors

The pd_v2 priors, with these scales:

| scale | value |
|---|---|
{priors}

## Provenance

- Design digest: `{design.digest()}`
- Program sha256: `{digest}`

## Known limits

- Only the population program is generated. No forecast or conditional program is registered.
- The default prior initial values of `fit` assume the pd_v2 shapes. Pass `inits="random"` for other sizes.
- A design that fits the data is not thereby identified. Check contraction before reading parameters.
"""


@validation("TESTED")
def build_model(
    design: ModelDesign,
    directory: str | Path,
    *,
    register: bool = True,
    replace: bool = False,
) -> Any:
    """Write the program, design and card of `design` to `directory/<name>` and register the model.

    The registered `ModelSpec` holds the program's sha256 and is labelled EXPERIMENTAL. An existing
    folder holding a different program raises FileExistsError unless `replace` is set. The name
    pd_v2 and the names of the shipped models are refused. Returns the `ModelSpec`.

    Validation: TESTED.
    """
    from symphony_dt.models import ModelSpec, list_models, register_model

    builtin = {"pd_v2", "pd_bb", "pd_jm", "pd_kf"}
    if design.name in builtin:
        raise ValueError(f"{design.name} is a shipped model; give the design another name")
    text = generate_stan(design)
    folder = Path(directory) / design.name
    program = folder / "model.stan"
    if program.exists() and program.read_text() != text and not replace:
        raise FileExistsError(f"{program} holds a different program; pass replace=True to overwrite it")
    if register and design.name in list_models() and not replace:
        raise ValueError(f"model {design.name} is already registered; pass replace=True")
    folder.mkdir(parents=True, exist_ok=True)
    program.write_text(text)
    digest = hashlib.sha256(program.read_bytes()).hexdigest()
    (folder / "design.yaml").write_text(design.to_yaml())
    card = folder / "card.md"
    card.write_text(_card(design, digest))
    spec = ModelSpec(
        name=design.name,
        programs={"model": program},
        digests={"model": digest},
        card=card,
        description=design.description or f"generated from design {design.digest()[:12]}",
        validation="EXPERIMENTAL",
    )
    if register:
        register_model(spec, replace=replace)
    return spec
