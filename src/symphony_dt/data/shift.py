"""Covariate-shift diagnostics: how far does an external cohort sit from the development cohort?

Three views are joined in one report. Standardised mean differences compare each baseline covariate, baseline score
and follow-up feature (Austin, 2009). The design envelope of `check_envelope` is run on both cohorts, and the share
of external participants inside the central development range is given for each continuous feature. A domain
classifier, a ridge logistic regression cross-fitted over folds, gives an AUC for telling the cohorts apart. An AUC
near one half means the classifier finds little shift in these features. Every output is an aggregate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from symphony_dt import constants as C
from symphony_dt.data.dataset import TwinDataset
from symphony_dt.data.envelope import check_envelope
from symphony_dt.labels import validation

__all__ = [
    "CovariateShiftReport",
    "DomainClassifierResult",
    "covariate_shift",
    "domain_classifier_auc",
    "participant_features",
    "standardised_differences",
]

_EXCLUDED = {"participant_id"}


@validation("TESTED")
def participant_features(
    dataset: TwinDataset,
    *,
    covariates: Sequence[str] | None = None,
    baseline_window_days: int = 180,
) -> pd.DataFrame:
    """Return one row per participant of baseline covariates, baseline scores and follow-up features.

    Numeric columns of `participants` are kept as they are. Text columns, such as `cohort`, become one indicator
    per level, named `column=level`. `covariates` restricts the participant columns used. Each endpoint gives a
    `baseline_<endpoint>` column, its first score within `baseline_window_days` of the first visit. A `ledd`
    column in `visits` gives `baseline_ledd`. Every participant also gets `n_visits`, `follow_up_years` and
    `median_interval_years`. Missing values stay missing.

    Validation: TESTED.
    """
    if baseline_window_days < 0:
        raise ValueError("baseline_window_days must be non-negative")
    p = dataset.participants.set_index("participant_id")
    columns = [c for c in p.columns if c not in _EXCLUDED] if covariates is None else list(covariates)
    unknown = [c for c in columns if c not in p.columns]
    if unknown:
        raise ValueError(f"no participant columns {unknown}")
    parts: list[pd.DataFrame] = []
    for col in columns:
        series = p[col]
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            parts.append(pd.to_numeric(series, errors="coerce").astype(float).to_frame(col))
        else:
            labels = series.astype("string")
            for level in sorted(labels.dropna().unique()):
                ind = (labels == level).astype(float)
                ind[labels.isna()] = np.nan
                parts.append(ind.to_frame(f"{col}={level}"))
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=p.index)

    visits = dataset.visit_table()
    first = visits.groupby("participant_id")["time_days"].min()
    obs = dataset.observations.merge(first.rename("first_day"), left_on="participant_id", right_index=True)
    obs = obs[obs["time_days"] - obs["first_day"] <= baseline_window_days]
    obs = obs.sort_values(["participant_id", "endpoint", "time_days"], kind="mergesort")
    base = obs.groupby(["participant_id", "endpoint"])["value"].first().unstack()
    for name in dataset.instruments.names():
        values = base[name] if name in base.columns else pd.Series(dtype=float)
        out[f"baseline_{name}"] = values.reindex(out.index).astype(float)
    if dataset.visits is not None and "ledd" in dataset.visits.columns:
        ledd = visits.sort_values(["participant_id", "time_days"]).groupby("participant_id")["ledd"].first()
        out["baseline_ledd"] = pd.to_numeric(ledd, errors="coerce").reindex(out.index).astype(float)

    per = visits.groupby("participant_id")
    gaps = per["time_days"].diff() / C.DAYS_PER_YEAR
    out["n_visits"] = per.size().reindex(out.index).astype(float)
    span = (per["time_days"].max() - per["time_days"].min()) / C.DAYS_PER_YEAR
    out["follow_up_years"] = span.reindex(out.index).astype(float)
    median_gap = gaps.groupby(visits["participant_id"]).median()
    out["median_interval_years"] = median_gap.reindex(out.index).astype(float)
    out.index.name = "participant_id"
    return out


@validation("TESTED")
def standardised_differences(
    development: pd.DataFrame,
    external: pd.DataFrame,
    *,
    threshold: float = 0.1,
    min_cell: int = 10,
) -> pd.DataFrame:
    """Return the standardised mean difference and variance ratio of each shared feature column.

    The difference is the external mean less the development mean, over the root mean of the two sample
    variances (Austin, 2009). Indicator columns use the same formula, which then compares proportions. `flag`
    marks differences beyond `threshold` in absolute value; 0.1 is a common convention, not a test. A feature
    with fewer than `min_cell` observed values in either cohort is suppressed.

    Validation: TESTED.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    shared = [c for c in development.columns if c in external.columns]
    rows = []
    for col in shared:
        d = pd.to_numeric(development[col], errors="coerce").dropna().to_numpy(float)
        e = pd.to_numeric(external[col], errors="coerce").dropna().to_numpy(float)
        row: dict[str, Any] = {
            "feature": col,
            "missing_development": round(1 - len(d) / max(len(development), 1), 4),
            "missing_external": round(1 - len(e) / max(len(external), 1), 4),
        }
        if len(d) < min_cell or len(e) < min_cell:
            row.update(
                suppressed=True,
                mean_development=np.nan,
                mean_external=np.nan,
                smd=np.nan,
                variance_ratio=np.nan,
                flag=False,
            )
        else:
            vd, ve = float(np.var(d, ddof=1)), float(np.var(e, ddof=1))
            diff = float(e.mean() - d.mean())
            pooled = float(np.sqrt((vd + ve) / 2))
            degenerate = 0.0 if diff == 0 else float(np.sign(diff) * np.inf)
            smd = diff / pooled if pooled > 0 else degenerate
            ratio = ve / vd if vd > 0 else (1.0 if ve == 0 else np.inf)
            row.update(
                suppressed=False,
                mean_development=float(d.mean()),
                mean_external=float(e.mean()),
                smd=smd,
                variance_ratio=float(ratio),
                flag=bool(abs(smd) > threshold),
            )
        rows.append(row)
    columns = [
        "feature",
        "mean_development",
        "mean_external",
        "smd",
        "variance_ratio",
        "missing_development",
        "missing_external",
        "flag",
        "suppressed",
    ]
    return pd.DataFrame(rows, columns=columns)


@validation("TESTED")
@dataclass
class DomainClassifierResult:
    """The cross-fitted domain classifier: AUC, its interval and the standardised coefficients.

    `coefficients` come from one fit on all participants, on standardised features. They show which features
    separate the cohorts most, and carry no causal meaning.

    Validation: TESTED.
    """

    auc: float
    auc_lo: float
    auc_hi: float
    folds: int
    penalty: float
    coefficients: pd.Series = field(repr=False)


def _ridge_logistic(
    x: NDArray[np.float64], y: NDArray[np.float64], penalty: float, *, max_iter: int = 100
) -> NDArray[np.float64]:
    """Fit a ridge logistic regression by Newton steps; the intercept is not penalised."""
    n, k = x.shape
    design = np.column_stack([np.ones(n), x])
    beta = np.zeros(k + 1)
    reg = np.full(k + 1, penalty)
    reg[0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(design @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = np.maximum(mu * (1 - mu), 1e-10)
        grad = design.T @ (y - mu) - reg * beta
        hess = (design * w[:, None]).T @ design + np.diag(reg) + 1e-9 * np.eye(k + 1)
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def _prepare(features: pd.DataFrame) -> pd.DataFrame:
    """Impute each column at its mean, add a missing indicator where needed and drop constant columns."""
    frame = features.apply(pd.to_numeric, errors="coerce").astype(float)
    out = {}
    for col in frame.columns:
        values = frame[col]
        if values.isna().all():
            continue
        if values.isna().any():
            out[f"{col} missing"] = values.isna().astype(float)
        out[col] = values.fillna(values.mean())
    prepared = pd.DataFrame(out, index=frame.index)
    keep = [c for c in prepared.columns if prepared[c].std(ddof=0) > 0]
    return prepared[keep]


@validation("TESTED")
def domain_classifier_auc(
    development: pd.DataFrame,
    external: pd.DataFrame,
    *,
    folds: int = 5,
    penalty: float = 1.0,
    bootstrap_replicates: int = 1000,
    seed: int = C.MASTER_SEED,
) -> DomainClassifierResult:
    """Estimate how well a classifier tells external from development participants, as a cross-fitted AUC.

    The two feature tables are stacked, missing values imputed at the pooled mean with a missing indicator, and
    columns standardised. A ridge logistic regression is fitted on all but one of `folds` stratified folds and
    scores the held-out fold. The AUC of the out-of-fold scores is near 0.5 when the classifier finds no shift
    and near 1 when the cohorts separate. The interval is a stratified participant bootstrap of the out-of-fold
    scores; it holds the fitted folds fixed, so it is somewhat too narrow.

    Validation: TESTED.
    """
    from symphony_dt.evaluate.metrics import auc_with_ties

    if folds < 2:
        raise ValueError("folds must be at least 2")
    if penalty <= 0:
        raise ValueError("penalty must be positive")
    if min(len(development), len(external)) < folds:
        raise ValueError("each cohort needs at least as many participants as folds")
    shared = [c for c in development.columns if c in external.columns]
    stacked = pd.concat([development[shared], external[shared]], ignore_index=True)
    y = np.r_[np.zeros(len(development)), np.ones(len(external))]
    prepared = _prepare(stacked)
    if prepared.shape[1] == 0:
        raise ValueError("no feature varies across the two cohorts")
    x = prepared.to_numpy(float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)

    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for label in (0.0, 1.0):
        idx = np.flatnonzero(y == label)
        fold_of[rng.permutation(idx)] = np.arange(len(idx)) % folds
    scores = np.empty(len(y))
    for f in range(folds):
        test = fold_of == f
        beta = _ridge_logistic(x[~test], y[~test], penalty)
        scores[test] = beta[0] + x[test] @ beta[1:]
    auc = auc_with_ties(scores, y)

    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = np.empty(bootstrap_replicates)
    for b in range(bootstrap_replicates):
        idx = np.r_[rng.choice(neg, len(neg)), rng.choice(pos, len(pos))]
        boot[b] = auc_with_ties(scores[idx], y[idx])
    lo, hi = np.quantile(boot, [0.025, 0.975]) if bootstrap_replicates else (np.nan, np.nan)
    full = _ridge_logistic(x, y, penalty)
    coefficients = pd.Series(full[1:], index=prepared.columns, name="coefficient")
    coefficients = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index)
    return DomainClassifierResult(
        auc=float(auc),
        auc_lo=float(lo),
        auc_hi=float(hi),
        folds=folds,
        penalty=penalty,
        coefficients=coefficients,
    )


def _align(development: pd.DataFrame, external: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give both tables the union of columns; a level indicator absent from one cohort is zero there."""
    columns = list(dict.fromkeys([*development.columns, *external.columns]))
    out = []
    for frame in (development, external):
        frame = frame.reindex(columns=columns)
        for col in columns:
            if "=" in col and col not in development.columns.intersection(external.columns):
                frame[col] = frame[col].fillna(0.0)
        out.append(frame)
    return out[0], out[1]


def _support_overlap(development: pd.DataFrame, external: pd.DataFrame, coverage: float, min_cell: int) -> pd.DataFrame:
    """Share of external participants inside the central development range of each continuous feature."""
    alpha = (1 - coverage) / 2
    rows = []
    for col in [c for c in development.columns if c in external.columns]:
        d = pd.to_numeric(development[col], errors="coerce").dropna()
        e = pd.to_numeric(external[col], errors="coerce").dropna()
        if d.nunique() <= 2:
            continue
        if len(d) < min_cell or len(e) < min_cell:
            rows.append({"feature": col, "share_inside": np.nan, "suppressed": True})
            continue
        lo, hi = d.quantile([alpha, 1 - alpha])
        inside = float(((e >= lo) & (e <= hi)).mean())
        rows.append({"feature": col, "share_inside": round(inside, 4), "suppressed": False})
    return pd.DataFrame(rows, columns=["feature", "share_inside", "suppressed"])


@validation("TESTED")
@dataclass
class CovariateShiftReport:
    """The result of `covariate_shift`: differences, envelope findings, support overlap and classifier AUC.

    Validation: TESTED.
    """

    n_development: int
    n_external: int
    differences: pd.DataFrame
    overlap: pd.DataFrame
    envelope_development: list[str]
    envelope_external: list[str]
    classifier: DomainClassifierResult
    threshold: float
    coverage: float
    min_cell: int

    @property
    def flagged(self) -> list[str]:
        """Features whose standardised difference exceeds the threshold."""
        return [str(f) for f in self.differences.loc[self.differences["flag"], "feature"]]

    @property
    def envelope_new(self) -> list[str]:
        """Envelope codes raised for the external cohort but not for the development cohort."""
        seen = set(self.envelope_development)
        return [c for c in dict.fromkeys(self.envelope_external) if c not in seen]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary.

        Validation: TESTED.
        """

        def clean(frame: pd.DataFrame) -> list[dict[str, Any]]:
            records = frame.astype(object).where(frame.notna(), None).to_dict("records")
            return [{str(k): v for k, v in r.items()} for r in records]

        return {
            "n_development": self.n_development,
            "n_external": self.n_external,
            "threshold": self.threshold,
            "coverage": self.coverage,
            "differences": clean(self.differences),
            "overlap": clean(self.overlap),
            "envelope_development": self.envelope_development,
            "envelope_external": self.envelope_external,
            "envelope_new": self.envelope_new,
            "classifier": {
                "auc": self.classifier.auc,
                "auc_lo": self.classifier.auc_lo,
                "auc_hi": self.classifier.auc_hi,
                "folds": self.classifier.folds,
                "penalty": self.classifier.penalty,
                "coefficients": {str(k): float(v) for k, v in self.classifier.coefficients.items()},
            },
        }

    def to_markdown(self) -> str:
        """Return the report as Markdown tables.

        Validation: TESTED.
        """
        c = self.classifier
        lines = [
            "## Covariate shift",
            "",
            "| quantity | value |",
            "|---|---|",
            f"| development participants | {self.n_development} |",
            f"| external participants | {self.n_external} |",
            f"| domain classifier AUC | {c.auc:.3f} [{c.auc_lo:.3f}, {c.auc_hi:.3f}] |",
            f"| features beyond SMD {self.threshold:g} | {len(self.flagged)} of {len(self.differences)} |",
            f"| envelope codes new in external | {', '.join(self.envelope_new) or 'none'} |",
            "",
            "## Standardised differences",
            "",
            "| feature | development mean | external mean | SMD | variance ratio | flag |",
            "|---|---|---|---|---|---|",
        ]
        for r in self.differences.itertuples(index=False):
            if r.suppressed:
                lines.append(f"| {r.feature} | suppressed | suppressed | | | |")
            else:
                flag = "yes" if r.flag else ""
                lines.append(
                    f"| {r.feature} | {r.mean_development:.3g} | {r.mean_external:.3g} | {r.smd:.3f} | "
                    f"{r.variance_ratio:.3f} | {flag} |"
                )
        lines += [
            "",
            f"## External share inside the central {self.coverage:.0%} development range",
            "",
            "| feature | share inside |",
            "|---|---|",
        ]
        for r in self.overlap.itertuples(index=False):
            lines.append(f"| {r.feature} | {'suppressed' if r.suppressed else f'{r.share_inside:.3f}'} |")
        return "\n".join(lines) + "\n"

    def plot(self, *, ax: Any = None) -> Any:
        """Draw the standardised differences as a dot plot; see `plots.plot_covariate_shift`.

        Validation: TESTED.
        """
        from symphony_dt.plots import plot_covariate_shift

        return plot_covariate_shift(self, ax=ax)


@validation("TESTED")
def covariate_shift(
    development: TwinDataset,
    external: TwinDataset,
    *,
    covariates: Sequence[str] | None = None,
    baseline_window_days: int = 180,
    threshold: float = 0.1,
    coverage: float = 0.95,
    folds: int = 5,
    penalty: float = 1.0,
    bootstrap_replicates: int = 1000,
    min_cell: int = 10,
    model: str = "pd_v2",
    seed: int = C.MASTER_SEED,
) -> CovariateShiftReport:
    """Compare an external cohort with the development cohort and report the shift in aggregates only.

    Features come from `participant_features` on each dataset. The report holds standardised differences, the
    envelope codes of `check_envelope` for each cohort, the external share inside the central `coverage` range of
    each continuous development feature, and the domain classifier AUC of `domain_classifier_auc`. Each cohort
    needs at least `min_cell` participants. The diagnostics describe association between cohort and features;
    they do not say whether a forecast will transfer.

    Validation: TESTED.
    """
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie strictly between 0 and 1")
    if min_cell < 1:
        raise ValueError("min_cell must be at least 1")
    n_dev, n_ext = len(development.participants), len(external.participants)
    if min(n_dev, n_ext) < min_cell:
        raise ValueError(f"each cohort needs at least {min_cell} participants")
    fd = participant_features(development, covariates=covariates, baseline_window_days=baseline_window_days)
    fe = participant_features(external, covariates=covariates, baseline_window_days=baseline_window_days)
    fd, fe = _align(fd, fe)
    return CovariateShiftReport(
        n_development=n_dev,
        n_external=n_ext,
        differences=standardised_differences(fd, fe, threshold=threshold, min_cell=min_cell),
        overlap=_support_overlap(fd, fe, coverage, min_cell),
        envelope_development=check_envelope(development, model=model).codes(),
        envelope_external=check_envelope(external, model=model).codes(),
        classifier=domain_classifier_auc(
            fd, fe, folds=folds, penalty=penalty, bootstrap_replicates=bootstrap_replicates, seed=seed
        ),
        threshold=threshold,
        coverage=coverage,
        min_cell=min_cell,
    )
