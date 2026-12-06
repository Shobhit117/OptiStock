"""
Typed forecast output contracts and column-naming conventions (`models/contracts.py`).

What this module does
---------------------
Replaces implicit string-suffix conventions (`<target>_mu`, `<target>_alpha`, `<target>_pi`,
`<target>_lambda`, `<target>_q<tau>`) and private DataFrame flags (`_pit_use_quantiles`) with
an explicit, immutable :class:`ForecastSchema` descriptor attached to forecasters and their
prediction DataFrames (`pred_df.attrs["forecast_schema"]`).

When a caller passes a plain DataFrame loaded from CSV/Parquet or constructed manually in a
test, :meth:`ForecastSchema.from_dataframe` reconstructs the matching :class:`ForecastSchema`
automatically so backward compatibility is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Mapping, Sequence

import pandas as pd

from probabilistic_modeling.distributions.quantile import DEFAULT_QUANTILES, validate_quantile_levels


class ForecastRepresentation(str, Enum):
    """Canonical predictive distribution representations produced by forecasters."""

    PARAMETRIC_GLM = "parametric_glm"
    PARAMETRIC_HURDLE = "parametric_hurdle"
    QUANTILES = "quantiles"
    POINT = "point"
    HYBRID = "hybrid"


def mean_col_name(target_col: str) -> str:
    """Canonical expected-value column name ``f"{target_col}_mu"``."""
    return f"{target_col}_mu"


def alpha_col_name(target_col: str) -> str:
    """Canonical NB2 dispersion column name ``f"{target_col}_alpha"``."""
    return f"{target_col}_alpha"


def pi_col_name(target_col: str) -> str:
    """Canonical hurdle positive-probability column name ``f"{target_col}_pi"``."""
    return f"{target_col}_pi"


def lambda_col_name(target_col: str) -> str:
    """Canonical zero-truncated count rate column name ``f"{target_col}_lambda"``."""
    return f"{target_col}_lambda"


def quantile_col_name(target_col: str, level: float) -> str:
    """
    Canonical column name ``f"{target_col}_q{level:g}"`` (e.g. ``"target_t_plus_0_q0.95"``)
    used to store predicted quantiles in DataFrames across all quantile forecasters and DDLT.
    """
    return f"{target_col}_q{float(level):g}"


_VALID_REPRESENTATIONS = frozenset(r.value for r in ForecastRepresentation)


@dataclass(frozen=True, init=False)
class ForecastSchema:
    """
    Immutable descriptor of the horizon forecast columns and predictive representation
    carried by a forecaster's output DataFrame.

    Attributes
    ----------
    target_cols : tuple[str, ...]
        Ordered horizon target names (e.g. ``("target_t_plus_0", ..., "target_t_plus_6")``).
    representation : str
        One of ``"parametric_glm"``, ``"parametric_hurdle"``, ``"quantiles"``, ``"point"``,
        or ``"hybrid"`` (for routed multi-branch forecasters).
    quantiles : tuple[float, ...]
        Sorted quantile levels when ``representation`` is ``"quantiles"`` or ``"hybrid"``.
    forecaster_type : str
        Identifier of the originating forecaster (e.g. ``"glm"``, ``"catboost"``, ``"xgboost_mean"``).
    route_col : str | None
        Routing column name (e.g. ``"model_route"``) when ``representation == "hybrid"``.
    route_representations : tuple[tuple[str, str], ...]
        Sorted ``(route_name, representation)`` pairs for ``"hybrid"`` schemas.
    """

    target_cols: tuple[str, ...]
    representation: str
    quantiles: tuple[float, ...]
    forecaster_type: str
    route_col: str | None
    route_representations: tuple[tuple[str, str], ...]

    def __init__(
        self,
        target_cols: Sequence[str] = (),
        representation: str | ForecastRepresentation = ForecastRepresentation.POINT,
        quantiles: Sequence[float] = (),
        forecaster_type: str = "unknown",
        route_col: str | None = None,
        route_representations: Mapping[str, str | ForecastRepresentation] | Sequence[tuple[str, str]] | None = None,
    ) -> None:
        rep_str = representation.value if isinstance(representation, ForecastRepresentation) else str(representation)
        if rep_str not in _VALID_REPRESENTATIONS:
            raise ValueError(
                f"Unsupported ForecastSchema representation {rep_str!r}. "
                f"Expected one of {sorted(_VALID_REPRESENTATIONS)}."
            )
        q_tuple = (
            tuple(float(q) for q in validate_quantile_levels(quantiles))
            if quantiles is not None and len(quantiles) > 0
            else ()
        )
        if route_representations is None:
            routes_tuple: tuple[tuple[str, str], ...] = ()
        elif isinstance(route_representations, Mapping):
            routes_tuple = tuple(
                sorted(
                    (
                        str(k),
                        v.value if isinstance(v, ForecastRepresentation) else str(v),
                    )
                    for k, v in route_representations.items()
                )
            )
        else:
            routes_tuple = tuple(
                sorted((str(k), str(v)) for k, v in route_representations)
            )

        object.__setattr__(self, "target_cols", tuple(str(t) for t in target_cols))
        object.__setattr__(self, "representation", rep_str)
        object.__setattr__(self, "quantiles", q_tuple)
        object.__setattr__(self, "forecaster_type", str(forecaster_type))
        object.__setattr__(self, "route_col", str(route_col) if route_col is not None else None)
        object.__setattr__(self, "route_representations", routes_tuple)

    @property
    def supports_ddlt(self) -> bool:
        """Return True if this forecast representation specifies a full predictive distribution."""
        return self.representation != ForecastRepresentation.POINT.value

    @property
    def is_parametric(self) -> bool:
        """Return True for standard or zero-hurdle parametric count representations."""
        return self.representation in (
            ForecastRepresentation.PARAMETRIC_GLM.value,
            ForecastRepresentation.PARAMETRIC_HURDLE.value,
        )

    @property
    def is_hurdle(self) -> bool:
        """Return True when zero-hurdle (`pi`, `lambda`) parameters are primary."""
        return self.representation == ForecastRepresentation.PARAMETRIC_HURDLE.value

    @property
    def is_quantiles(self) -> bool:
        """Return True when a non-parametric quantile grid is primary."""
        return self.representation == ForecastRepresentation.QUANTILES.value

    @property
    def is_hybrid(self) -> bool:
        """Return True when rows are routed across heterogeneous branch representations."""
        return self.representation == ForecastRepresentation.HYBRID.value

    @property
    def route_map(self) -> dict[str, str]:
        """Mapping from route label (e.g. ``'primary'``) to its :class:`ForecastRepresentation` value."""
        return dict(self.route_representations)

    def mean_col(self, target_col: str) -> str:
        return mean_col_name(target_col)

    def mean_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        return [mean_col_name(t) for t in targets]

    def alpha_col(self, target_col: str) -> str:
        return alpha_col_name(target_col)

    def alpha_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        return [alpha_col_name(t) for t in targets]

    def pi_col(self, target_col: str) -> str:
        return pi_col_name(target_col)

    def pi_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        return [pi_col_name(t) for t in targets]

    def lambda_col(self, target_col: str) -> str:
        return lambda_col_name(target_col)

    def lambda_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        return [lambda_col_name(t) for t in targets]

    def quantile_col(self, target_col: str, level: float) -> str:
        return quantile_col_name(target_col, level)

    def quantile_cols(
        self,
        target_col: str,
        quantiles: Sequence[float] | None = None,
    ) -> list[str]:
        q_lv = self.quantiles if quantiles is None else quantiles
        return [quantile_col_name(target_col, float(q)) for q in q_lv]

    def all_quantile_cols(
        self,
        target_cols: Sequence[str] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        q_lv = self.quantiles if quantiles is None else quantiles
        return [quantile_col_name(t, float(q)) for t in targets for q in q_lv]

    def required_prediction_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        """Return the columns expected to exist on a scored prediction DataFrame."""
        targets = tuple(self.target_cols if target_cols is None else target_cols)
        if not targets:
            return []
        if self.representation == ForecastRepresentation.PARAMETRIC_HURDLE.value:
            return [*self.mu_and_alpha_cols(targets), *self.pi_cols(targets), *self.lambda_cols(targets)]
        if self.representation == ForecastRepresentation.PARAMETRIC_GLM.value:
            return self.mu_and_alpha_cols(targets)
        if self.representation == ForecastRepresentation.QUANTILES.value:
            return self.all_quantile_cols(targets)
        return self.mean_cols(targets)

    def mu_and_alpha_cols(self, target_cols: Sequence[str] | None = None) -> list[str]:
        targets = self.target_cols if target_cols is None else target_cols
        return [*self.mean_cols(targets), *self.alpha_cols(targets)]

    def has_predictions(self, df: pd.DataFrame, target_cols: Sequence[str] | None = None) -> bool:
        """Return True if ``df`` already contains all required prediction columns for this schema."""
        req = self.required_prediction_cols(target_cols)
        return bool(req) and all(c in df.columns for c in req)

    def for_targets(self, target_cols: Sequence[str]) -> "ForecastSchema":
        """Return a copy of this schema scoped to ``target_cols``."""
        return ForecastSchema(
            target_cols=target_cols,
            representation=self.representation,
            quantiles=self.quantiles,
            forecaster_type=self.forecaster_type,
            route_col=self.route_col,
            route_representations=self.route_representations,
        )

    def attach(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach this schema to ``df.attrs['forecast_schema']`` and return ``df``."""
        df.attrs["forecast_schema"] = self
        return df

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_cols": list(self.target_cols),
            "representation": self.representation,
            "quantiles": list(self.quantiles),
            "forecaster_type": self.forecaster_type,
            "route_col": self.route_col,
            "route_representations": dict(self.route_representations),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ForecastSchema":
        return cls(
            target_cols=data.get("target_cols", ()),
            representation=data.get("representation", ForecastRepresentation.POINT.value),
            quantiles=data.get("quantiles", ()),
            forecaster_type=data.get("forecaster_type", "unknown"),
            route_col=data.get("route_col"),
            route_representations=data.get("route_representations"),
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        target_cols: Sequence[str] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> "ForecastSchema":
        """
        Retrieve ``df.attrs['forecast_schema']`` when present and consistent with ``df.columns``,
        otherwise infer a :class:`ForecastSchema` from the columns present in ``df``.
        """
        existing = df.attrs.get("forecast_schema")
        if isinstance(existing, ForecastSchema):
            eff_targets = tuple(target_cols) if target_cols is not None else existing.target_cols
            scoped = existing.for_targets(eff_targets) if eff_targets != existing.target_cols else existing
            if scoped.has_predictions(df) or (
                scoped.is_hybrid and all(mean_col_name(t) in df.columns for t in scoped.target_cols)
            ):
                return scoped

        # Infer target_cols if omitted:
        if target_cols is None:
            inferred_targets: list[str] = []
            for col in df.columns:
                if col.endswith("_mu") and col[:-3]:
                    inferred_targets.append(col[:-3])
            if not inferred_targets:
                q_pat = re.compile(r"^(.+)_q0?\.\d+$")
                seen: dict[str, None] = {}
                for col in df.columns:
                    m = q_pat.match(str(col))
                    if m:
                        seen.setdefault(m.group(1), None)
                inferred_targets = list(seen.keys())
            targets = tuple(inferred_targets)
        else:
            targets = tuple(str(t) for t in target_cols)

        if not targets:
            return cls(target_cols=(), representation=ForecastRepresentation.POINT)

        # Infer quantile grid on df if present:
        if quantiles is not None and len(quantiles) > 0:
            cand_q = tuple(float(q) for q in validate_quantile_levels(quantiles))
        else:
            prefix = f"{targets[0]}_q"
            parsed_q: list[float] = []
            for col in df.columns:
                s = str(col)
                if s.startswith(prefix):
                    try:
                        val = float(s[len(prefix) :])
                        if 0.0 < val < 1.0:
                            parsed_q.append(val)
                    except ValueError:
                        continue
            cand_q = tuple(sorted(set(parsed_q))) if parsed_q else DEFAULT_QUANTILES

        has_q = len(cand_q) > 0 and all(quantile_col_name(t, q) in df.columns for t in targets for q in cand_q)
        has_hurdle = all(pi_col_name(t) in df.columns and lambda_col_name(t) in df.columns for t in targets)
        has_alpha = all(alpha_col_name(t) in df.columns for t in targets)

        if "model_route" in df.columns and (has_q and (has_alpha or has_hurdle)):
            prim_rep = (
                ForecastRepresentation.PARAMETRIC_HURDLE.value
                if has_hurdle
                else ForecastRepresentation.PARAMETRIC_GLM.value
            )
            return cls(
                target_cols=targets,
                representation=ForecastRepresentation.HYBRID,
                quantiles=cand_q if has_q else (),
                forecaster_type="regime_router",
                route_col="model_route",
                route_representations={
                    "primary": prim_rep,
                    "intermittent": ForecastRepresentation.QUANTILES.value if has_q else prim_rep,
                },
            )
        if has_hurdle:
            return cls(
                target_cols=targets,
                representation=ForecastRepresentation.PARAMETRIC_HURDLE,
                quantiles=cand_q if has_q else (),
            )
        if has_alpha and not has_q:
            return cls(
                target_cols=targets,
                representation=ForecastRepresentation.PARAMETRIC_GLM,
            )
        if has_q:
            return cls(
                target_cols=targets,
                representation=ForecastRepresentation.QUANTILES,
                quantiles=cand_q,
            )
        if has_alpha:
            return cls(
                target_cols=targets,
                representation=ForecastRepresentation.PARAMETRIC_GLM,
            )
        return cls(target_cols=targets, representation=ForecastRepresentation.POINT)
