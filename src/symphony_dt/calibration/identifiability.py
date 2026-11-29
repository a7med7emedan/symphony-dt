"""Identifiability: prior to posterior contraction and posterior z-scores per global parameter.

Contraction compares the posterior variance of a parameter with its prior variance,
1 - var_posterior / var_prior. Near 1 the data pin the parameter down. Near 0 the posterior is
little narrower than the prior, so the parameter is weakly identified by these data. The posterior
z-score, (posterior mean - true value) / posterior sd, needs a known true value, as in a simulation
study. A large |z| means the posterior concentrates away from the truth. Betancourt (2018) and
Schad, Betancourt and Vasishth (2021) plot one against the other to read both at once.

Contraction describes what one data set says about one parameter under this model. It is not a
proof of identifiability, and a strong contraction can still sit on the wrong value.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from symphony_dt.labels import validation

__all__ = [
    "IdentifiabilityReport",
    "identifiability_report",
    "pd_v2_prior_draws",
    "posterior_contraction",
    "posterior_z_score",
]

#: Below this contraction a parameter is flagged as weakly identified.
WEAK_CONTRACTION = 0.1
#: Above this |z| a parameter is flagged as concentrating away from its true value.
Z_LIMIT = 3.0


@validation("TESTED")
def posterior_contraction(prior_draws: ArrayLike, posterior_draws: ArrayLike) -> float:
    """Return 1 - var(posterior) / var(prior) for one parameter.

    Both arguments are draws of the same scalar; any shape is flattened. The result is NaN when
    the prior variance is zero. It can be negative when the posterior is wider than the prior.

    Validation: TESTED.
    """
    prior = np.asarray(prior_draws, float).ravel()
    post = np.asarray(posterior_draws, float).ravel()
    if prior.size < 2 or post.size < 2:
        raise ValueError("need at least two prior and two posterior draws")
    v_prior = float(np.var(prior, ddof=1))
    if v_prior == 0:
        return float("nan")
    return 1.0 - float(np.var(post, ddof=1)) / v_prior


@validation("TESTED")
def posterior_z_score(posterior_draws: ArrayLike, truth: float) -> float:
    """Return (posterior mean - truth) / posterior sd for one parameter.

    Validation: TESTED.
    """
    post = np.asarray(posterior_draws, float).ravel()
    if post.size < 2:
        raise ValueError("need at least two posterior draws")
    sd = float(np.std(post, ddof=1))
    if sd == 0:
        return float("nan")
    return (float(np.mean(post)) - float(truth)) / sd


@validation("TESTED")
def pd_v2_prior_draws(
    n_draws: int = 4000, *, seed: int = 0, hyper: Mapping[str, Any] | None = None
) -> dict[str, NDArray[np.float64]]:
    """Return draws of every global pd_v2 parameter from its prior, keyed by Stan name.

    Names follow Stan's convention, such as `mu_r[1]` and `Gamma[2,3]`. The draws come from
    `draw_prior`, so they match the Stan program's priors, half-normals included. Pathway loadings
    are left out because the primary model has no pathway covariates.

    Validation: TESTED.
    """
    from symphony_dt.data.simulate import draw_prior, flatten_theta

    if n_draws < 2:
        raise ValueError("n_draws must be at least 2")
    rng = np.random.default_rng(seed)
    rows = [flatten_theta({k: v for k, v in draw_prior(rng, 0, hyper).items() if k != "Amat"}) for _ in range(n_draws)]
    return {name: np.array([r[name] for r in rows], float) for name in rows[0]}


def _csv_name(name: str) -> str:
    """Return the chain CSV column of a Stan name: `Gamma[2,3]` becomes `Gamma.2.3`."""
    return name.replace("[", ".").replace("]", "").replace(",", ".")


@validation("TESTED")
@dataclass(frozen=True)
class IdentifiabilityReport:
    """Contraction and, when true values are known, posterior z-scores per parameter.

    `table` has one row per parameter with the prior and posterior sd, the posterior mean, the
    contraction, the z-score and a flag. The flag holds "weak" for contraction below `weak` and
    "off truth" for |z| above `z_limit`, joined by "; " when both apply, or is empty.

    Validation: TESTED.
    """

    table: pd.DataFrame
    weak: float
    z_limit: float

    def flagged(self) -> pd.DataFrame:
        """Return the rows that carry a flag.

        Validation: TESTED.
        """
        return self.table[self.table["flag"] != ""]

    def to_markdown(self) -> str:
        """Return the table as Markdown, one row per parameter.

        Validation: TESTED.
        """
        head = ["parameter", "prior sd", "posterior sd", "contraction", "z", "flag"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for row in self.table.itertuples(index=False):
            z = "" if not np.isfinite(row.z) else f"{row.z:.2f}"
            vals = [
                row.parameter,
                f"{row.prior_sd:.3g}",
                f"{row.posterior_sd:.3g}",
                f"{row.contraction:.2f}",
                z,
                row.flag,
            ]
            lines.append("| " + " | ".join(str(v) for v in vals) + " |")
        return "\n".join(lines) + "\n"

    def plot(self, *, ax: Any = None) -> Any:
        """Plot contraction per parameter, or against the z-score; see `plots.plot_identifiability`.

        Validation: TESTED.
        """
        from symphony_dt.plots import plot_identifiability

        return plot_identifiability(self, ax=ax)


@validation("TESTED")
def identifiability_report(
    posterior: Any,
    prior: Mapping[str, ArrayLike],
    truth: Mapping[str, float] | None = None,
    *,
    weak: float = WEAK_CONTRACTION,
    z_limit: float = Z_LIMIT,
) -> IdentifiabilityReport:
    """Score contraction, and z-scores when `truth` is given, for every parameter in `prior`.

    `prior` maps Stan names to prior draws, for example from `pd_v2_prior_draws`. `posterior` is a
    `FitResult` or a mapping from the same names to posterior draws. A parameter missing from the
    posterior is an error, so a renamed parameter cannot drop out of the report unseen.

    Validation: TESTED.
    """
    if not 0 < weak < 1:
        raise ValueError("weak must lie in (0, 1)")
    if z_limit <= 0:
        raise ValueError("z_limit must be positive")
    if not prior:
        raise ValueError("prior holds no parameters")
    fetch = getattr(posterior, "draws", None)
    rows: list[dict[str, Any]] = []
    for name, prior_draws in prior.items():
        if callable(fetch):
            post = np.asarray(fetch(_csv_name(name)), float)
        elif name in posterior:
            post = np.asarray(posterior[name], float)
        else:
            raise ValueError(f"parameter {name!r} has no posterior draws")
        pr = np.asarray(prior_draws, float).ravel()
        z = posterior_z_score(post, truth[name]) if truth is not None and name in truth else float("nan")
        c = posterior_contraction(pr, post)
        flags = [f for f, hit in (("weak", c < weak), ("off truth", abs(z) > z_limit)) if hit]
        rows.append(
            {
                "parameter": name,
                "prior_sd": float(np.std(pr, ddof=1)),
                "posterior_mean": float(np.mean(post)),
                "posterior_sd": float(np.std(post.ravel(), ddof=1)),
                "contraction": c,
                "z": z,
                "flag": "; ".join(flags),
            }
        )
    return IdentifiabilityReport(table=pd.DataFrame(rows), weak=weak, z_limit=z_limit)
