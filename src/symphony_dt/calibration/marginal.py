"""Speed and calibration of pd_kf against pd_v2 on the same synthetic cohort.

pd_kf integrates pd_v2's process innovations out with an extended Kalman filter, so it samples far
fewer parameters. `marginal_comparison` fits both models to one cohort simulated from pd_v2. It
reports the sampled dimension, wall time, the lowest bulk ESS of the globals per second, the worst
R-hat, divergences and the share of true globals inside their central posterior interval. One cohort
gives a rough picture only; repeated cohorts or an SBC run are needed for a calibration claim.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from symphony_dt.labels import validation

__all__ = ["MarginalComparison", "marginal_comparison", "sampled_dimension"]

_SUMMARY_COLUMNS = (
    "model",
    "sampled_dimension",
    "wall_seconds",
    "min_ess_bulk",
    "min_ess_bulk_per_second",
    "max_rhat",
    "divergences",
    "n_globals",
    "coverage",
)


@validation("TESTED")
def sampled_dimension(data: Mapping[str, Any], model: str) -> int:
    """Return the number of unconstrained parameters that `model` samples for a pd_v2 data block.

    The globals number 37 plus 3 per pathway score. Each participant adds a start state and three rate
    deviations, six in all. pd_v2 adds three innovations per grid step; pd_kf integrates them out.

    Validation: TESTED.
    """
    if model not in ("pd_v2", "pd_kf"):
        raise ValueError("model must be pd_v2 or pd_kf")
    base = 37 + 3 * int(data["P"]) + 6 * int(data["N"])
    return base + (3 * int(data["n_steps"]) if model == "pd_v2" else 0)


def _column(name: str) -> str:
    return name.replace("[", ".").replace("]", "").replace(",", ".")


@validation("EXPERIMENTAL")
@dataclass
class MarginalComparison:
    """The result of `marginal_comparison`: one summary row per model and one row per parameter.

    Validation: EXPERIMENTAL.
    """

    summary: pd.DataFrame
    parameters: pd.DataFrame
    level: float = 0.9
    settings: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Return the summary as a Markdown table.

        Validation: EXPERIMENTAL.
        """
        lines = ["| " + " | ".join(_SUMMARY_COLUMNS) + " |", "|" + "---|" * len(_SUMMARY_COLUMNS)]
        for row in self.summary.itertuples(index=False):
            cells = []
            for value in row:
                cells.append(f"{value:.3g}" if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


@validation("EXPERIMENTAL")
def marginal_comparison(
    stan_data: Any,
    truth: Mapping[str, float],
    *,
    models: Sequence[str] = ("pd_v2", "pd_kf"),
    chains: int = 4,
    iter_warmup: int = 500,
    iter_sampling: int = 500,
    seed: int = 1,
    level: float = 0.9,
    output_root: str | Path | None = None,
) -> MarginalComparison:
    """Fit pd_v2 and pd_kf to one synthetic cohort and compare their speed and coverage.

    Both models are compiled before the clock starts, so wall time covers sampling only. Coverage is
    the share of true globals inside their central `level` posterior interval, pooled over chains.
    The convergence statistics come from the package's gates on all chains.

    Args:
        stan_data: A pd_v2 data block, such as `simulate_cohort(...).stan_data`.
        truth: The true globals, such as `simulate_cohort(...).truth()`.
        models: Models to fit, from pd_v2 and pd_kf.
        chains: Chains per model.
        iter_warmup: Warm-up iterations per chain.
        iter_sampling: Kept iterations per chain.
        seed: Sampler seed, shared by both models.
        level: Central interval level for coverage.
        output_root: Folder for the chains; a temporary folder when omitted.

    Returns:
        A `MarginalComparison` with a summary row per model.

    Validation: EXPERIMENTAL.
    """
    import tempfile

    from symphony_dt.fit import fit
    from symphony_dt.models import compile_model

    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")
    for name in models:
        sampled_dimension(stan_data.data, name)
    root = Path(output_root) if output_root is not None else Path(tempfile.mkdtemp(prefix="sdt-marginal-"))
    targets = {_column(k): float(v) for k, v in truth.items() if not k.startswith("Amat")}
    tail = (1.0 - level) / 2.0
    rows: list[dict[str, Any]] = []
    params: list[dict[str, Any]] = []
    for name in models:
        compile_model(name)
        started = time.perf_counter()
        result = fit(
            stan_data,
            model=name,
            chains=chains,
            iter_warmup=iter_warmup,
            iter_sampling=iter_sampling,
            seed=seed,
            output_dir=root / name,
        )
        wall = time.perf_counter() - started
        gates = result.gates()
        frame = pd.concat([pd.read_csv(f, comment="#") for f in result.csv_files], ignore_index=True)
        covered = []
        for column, value in targets.items():
            if column not in frame.columns:
                continue
            draws = frame[column].to_numpy(float)
            lo, hi = np.quantile(draws, [tail, 1.0 - tail])
            inside = bool(lo <= value <= hi)
            covered.append(inside)
            params.append(
                {
                    "model": name,
                    "parameter": column,
                    "truth": value,
                    "mean": float(draws.mean()),
                    "sd": float(draws.std(ddof=1)),
                    "lower": float(lo),
                    "upper": float(hi),
                    "covered": inside,
                }
            )
        rows.append(
            {
                "model": name,
                "sampled_dimension": sampled_dimension(stan_data.data, name),
                "wall_seconds": float(wall),
                "min_ess_bulk": float(gates.min_ess_bulk),
                "min_ess_bulk_per_second": float(gates.min_ess_bulk / wall) if wall > 0 else float("nan"),
                "max_rhat": float(gates.max_rhat),
                "divergences": int(gates.divergences),
                "n_globals": len(covered),
                "coverage": float(np.mean(covered)) if covered else float("nan"),
            }
        )
    settings = {"chains": chains, "iter_warmup": iter_warmup, "iter_sampling": iter_sampling, "seed": seed}
    return MarginalComparison(
        summary=pd.DataFrame(rows, columns=list(_SUMMARY_COLUMNS)),
        parameters=pd.DataFrame(params),
        level=level,
        settings=settings,
    )
