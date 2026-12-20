"""
Composable replenishment target-inventory policy strategies (`inventory/policies.py`).

What this module does
---------------------
Eliminates the 20+ parameter sprawl across :func:`resolve_target_inventory`,
:class:`InventorySimulator`, and :func:`simulate_inventory` by encapsulating each replenishment
rule into a self-contained, immutable :class:`ReplenishmentPolicy` strategy object:

- :class:`PrecomputedPolicy` (`"precomputed"`): Uses an existing `target_inventory` column.
- :class:`QuantilePolicy` (`"quantile"`): Evaluates DDLT quantiles `F^{-1}(alpha)` across
  discrete (`DiscreteDistribution`) or continuous (`ContinuousQuantileDistribution`) distributions.
- :class:`KingsPolicy` (`"kings"`): Classical Gaussian King's formula safety stock with trailing,
  seasonal, or model moments.
- :class:`ForecastKingsPolicy` (`"forecast_kings"`): Forward-looking multi-horizon ML/GLM forecast
  cycle stock paired with King's safety stock.
- :class:`NewsvendorPolicy` (`"newsvendor"`, `"newsvendor_kings"`, `"newsvendor_forecast_kings"`):
  Budget-constrained multi-product newsvendor optimization via Lagrangian bisection (`solver="exact"`,
  `"kings"`, or `"forecast_kings"`).
- :class:`AutoPolicy` (`"auto"`): Automatically selects `PrecomputedPolicy`, `NewsvendorPolicy`,
  or `QuantilePolicy` based on the columns present in `df`.

All legacy string policy names (`policy="quantile"`, `policy="forecast_kings"`, etc.) continue to
work seamlessly via :func:`coerce_policy`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution


@dataclass(frozen=True)
class PolicyContext:
    """Shared structural environment passed by the simulator or `resolve_target_inventory` to a policy."""

    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float = 1
    lead_time_keys: list[str] | None = None
    cycle_time: int = 1
    target_col: str = "target_inventory"
    dist_col: str = "demand_distribution"
    group_cols: list[str] | None = None
    history: pd.DataFrame | None = None
    ts_id_cols: list[str] | None = None
    period_col: str = "day"
    var_col: str = "demand"
    freq: str = "D"
    quantity_dtype: str = "int"  # "int" or "float"


def _effective_rounding(
    rounding: str | dict[Any, str],
    quantity_dtype: str,
    default_int_mode: str,
) -> str | dict[Any, str]:
    """Resolve `'auto'` rounding to `'none'` in float mode and `default_int_mode` in int mode."""
    if isinstance(rounding, str):
        r_norm = rounding.strip().lower()
        if r_norm == "auto":
            return "none" if quantity_dtype == "float" else default_int_mode
        if r_norm in ("exact", "continuous"):
            return "none"
        return r_norm
    return rounding


class ReplenishmentPolicy(ABC):
    """Abstract base strategy computing per-period order-up-to target inventory on a DataFrame."""

    policy_name: str = "custom"

    @abstractmethod
    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        """Return a DataFrame with `context.target_col` populated."""
        ...


@dataclass(frozen=True)
class PrecomputedPolicy(ReplenishmentPolicy):
    """Use an already-computed `target_inventory` column on `df`."""

    policy_name: str = "precomputed"

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        out = df.copy()
        if context.target_col not in out.columns:
            raise ValueError(f"Column '{context.target_col}' is required when policy='precomputed'.")
        return out


@dataclass(frozen=True)
class QuantilePolicy(ReplenishmentPolicy):
    """
    Service-level quantile policy ``S_{i,t} = F_{i,t}^{-1}(alpha_i)``.

    Parameters
    ----------
    service_level : float | dict[Any, float] | None, default 0.95
        Target cycle service level in `[0, 1]` (scalar, per-regime dict, or `None` to read
        `df['service_level']`).
    rounding : str | dict[Any, str], default "auto"
        `"ceil"`, `"round"`, `"regime_adaptive"`, `"none"` (continuous `float64`), per-regime dict,
        or `"auto"` (`"ceil"` for integer mode, `"none"` for float mode).
    """

    service_level: float | dict[Any, float] | None = 0.95
    rounding: str | dict[Any, str] = "auto"
    policy_name: str = "quantile"

    def __post_init__(self) -> None:
        if isinstance(self.rounding, str):
            r = self.rounding.strip().lower()
            if r not in ("auto", "ceil", "round", "regime_adaptive", "none", "exact", "continuous"):
                raise ValueError(
                    f"Unsupported QuantilePolicy rounding {self.rounding!r}. "
                    "Choose from 'auto', 'ceil', 'round', 'regime_adaptive', 'none', or a dict."
                )

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        from opti_stock.inventory.simulation import _resolve_quantile_targets

        eff_round = _effective_rounding(self.rounding, context.quantity_dtype, default_int_mode="ceil")
        return _resolve_quantile_targets(
            df,
            service_level=self.service_level,
            quantile_rounding=eff_round,
            target_col=context.target_col,
            dist_col=context.dist_col,
        )


@dataclass(frozen=True)
class KingsPolicy(ReplenishmentPolicy):
    """
    Classical Gaussian King's safety-stock policy ``S = (E[L]+R)*mu_D + z_alpha * sigma_King``.

    Parameters
    ----------
    service_level : float | dict[Any, float], default 0.95
        Target service level strictly in `(0, 1)` (scalar or per-regime dict).
    window : int, default 56
        Trailing lookback window in periods (`n_seasons = window // seasonal_period` for `"seasonal"`).
    method : {"trailing", "seasonal", "model"}, default "trailing"
        Moment estimation method.
    rounding : str | dict[Any, str], default "auto"
        `"round"`, `"ceil"`, `"regime_adaptive"`, `"none"` (continuous `float64`), per-regime dict,
        or `"auto"` (`"round"` for integer mode, `"none"` for float mode).
    seasonal_period : int | None, default None
        Explicit seasonal cycle override when `method="seasonal"`.
    """

    service_level: float | dict[Any, float] = 0.95
    window: int = 56
    method: str = "trailing"
    rounding: str | dict[Any, str] = "auto"
    seasonal_period: int | None = None
    policy_name: str = "kings"

    def __post_init__(self) -> None:
        m = self.method.strip().lower()
        if m not in ("trailing", "seasonal", "model"):
            raise ValueError(
                f"Unsupported KingsPolicy method {self.method!r}. Choose from 'trailing', 'seasonal', 'model'."
            )
        if int(self.window) < 1:
            raise ValueError("'window' must be >= 1.")

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        from opti_stock.inventory.simulation import compute_kings_target_inventory

        eff_round = _effective_rounding(self.rounding, context.quantity_dtype, default_int_mode="round")
        return compute_kings_target_inventory(
            df,
            lead_time=context.lead_time,
            lead_time_keys=context.lead_time_keys,
            cycle_time=context.cycle_time,
            service_level=0.95 if self.service_level is None else self.service_level,
            history=context.history,
            ts_id_cols=context.ts_id_cols,
            period_col=context.period_col,
            var_col=context.var_col,
            window=self.window,
            method=self.method,
            rounding=eff_round,
            target_col=context.target_col,
            dist_col=context.dist_col,
            seasonal_period=self.seasonal_period,
            freq=context.freq,
        )


@dataclass(frozen=True)
class ForecastKingsPolicy(ReplenishmentPolicy):
    """
    Hybrid policy pairing forward-looking multi-horizon point forecasts over ``E[L] + R`` periods
    for cycle stock with King's historical safety stock ``z_alpha * sigma_King``.
    """

    service_level: float | dict[Any, float] = 0.95
    window: int = 56
    method: str = "trailing"
    rounding: str | dict[Any, str] = "auto"
    forecast_cols: tuple[str, ...] | list[str] | None = None
    forecast_prefix: str = "target_t_plus_"
    forecast_suffix: str = "_mu"
    seasonal_period: int | None = None
    policy_name: str = "forecast_kings"

    def __post_init__(self) -> None:
        m = self.method.strip().lower()
        if m not in ("trailing", "seasonal", "model"):
            raise ValueError(
                f"Unsupported ForecastKingsPolicy method {self.method!r}. Choose from 'trailing' or 'seasonal'."
            )
        if int(self.window) < 1:
            raise ValueError("'window' must be >= 1.")

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        from opti_stock.inventory.simulation import compute_forecast_kings_target_inventory

        eff_method = "trailing" if self.method.strip().lower() == "model" else self.method
        eff_round = _effective_rounding(self.rounding, context.quantity_dtype, default_int_mode="round")
        return compute_forecast_kings_target_inventory(
            df,
            lead_time=context.lead_time,
            lead_time_keys=context.lead_time_keys,
            cycle_time=context.cycle_time,
            service_level=0.95 if self.service_level is None else self.service_level,
            history=context.history,
            ts_id_cols=context.ts_id_cols,
            period_col=context.period_col,
            var_col=context.var_col,
            window=self.window,
            kings_method=eff_method,
            rounding=eff_round,
            forecast_cols=list(self.forecast_cols) if self.forecast_cols is not None else None,
            forecast_prefix=self.forecast_prefix,
            forecast_suffix=self.forecast_suffix,
            target_col=context.target_col,
            seasonal_period=self.seasonal_period,
            freq=context.freq,
        )


@dataclass(frozen=True)
class NewsvendorPolicy(ReplenishmentPolicy):
    """
    Multi-constraint multi-product newsvendor policy (``A @ x <= b``, ``x >= x_min``, case packs,
    and shelf-life perishability).

    Parameters
    ----------
    budget : float | dict[Any, float], default float("inf")
        Available procurement budget per group (`float("inf")` solves without a budget row).
    solver : {"exact", "kings", "forecast_kings"}, default "exact"
        - `"exact"`: Solves over `df[dist_col]` (`DiscreteDistribution`, `ContinuousQuantileDistribution`,
          or `GaussianDemandDistribution`).
        - `"kings"`: Solves over trailing/seasonal Gaussian King's DDLT quantiles.
        - `"forecast_kings"`: Solves over multi-horizon forecast cycle stock + King's Gaussian sigma.
    rounding : str, default "auto"
        `"ceil"`, `"round"`, `"none"` (continuous `float64`), or `"auto"` (`"ceil"` for `"exact"`
        in int mode, `"round"` for King's in int mode, `"none"` in float mode).
    constraints : dict[str, float | dict[Any, float]] | None, default None
        Additional linear capacity constraints mapping DataFrame per-unit resource columns
        (e.g. `"unit_volume"`, `"cold_weight"`) to scalar or per-group capacities.
    A : np.ndarray | Sequence[Sequence[float]] | None, default None
        Optional explicit ``(M, N)`` linear constraint matrix ``A @ x <= b``.
    b : np.ndarray | Sequence[float] | float | None, default None
        Optional explicit ``(M,)`` capacity vector corresponding to ``A``.
    x_min : float | int | str | Sequence[float] | np.ndarray | None, default None
        Type-1 MOQ hard floor ``x >= x_min`` on target inventory (scalar, DataFrame column name, or 1D array).
    x_max : float | int | str | Sequence[float] | np.ndarray | None, default None
        Optional upper bound ``x <= x_max`` on target inventory.
    case_pack : float | int | str | Sequence[float] | np.ndarray | None, default None
        Optional target-inventory case-pack lattice step ``p_i > 0``.
    shelf_life : int | float | str | Sequence[float | int | None] | np.ndarray | None, default None
        Optional shelf life in periods (scalar, column name, or array). Automatically computes
        demand-during-shelf-life distributions (with CLT approximation for ``L >= clt_threshold``)
        when ``shelf_life_dist_col`` is not already attached to `df`.
    shelf_life_dist_col : str, default "shelf_life_distribution"
        Column name holding precomputed or auto-computed demand-during-shelf-life distributions.
    clt_threshold : int, default 30
        Shelf-life threshold ``L >= clt_threshold`` at which CLT :class:`GaussianDemandDistribution`
        is used instead of ``L``-fold discrete convolution.
    holding_cost : float | str | Sequence[float] | np.ndarray | None, default None
        Optional per-unit carry-over holding cost ``h_i >= 0``.
    opt_method : {"auto", "oda", "highs", "lagrangian"}, default "auto"
        Optimization backend (`"oda"` runs Perakis et al. Optimal Distribution Algorithm via
        Numba 1D coordinate binary searches; `"lagrangian"` is accepted as an alias).
    polish_discrete : bool, default True
        Whether to greedily pack remaining discrete capacity slack when generalized constraints are used.
    raise_on_infeasible : bool, default True
        Whether to raise ``ValueError`` if ``A @ x <= b`` and ``x_min <= x <= x_max`` is infeasible.
    """

    budget: float | dict[Any, float] = float("inf")
    solver: str = "exact"
    rounding: str = "auto"
    window: int = 56
    method: str = "trailing"
    forecast_cols: tuple[str, ...] | list[str] | None = None
    forecast_prefix: str = "target_t_plus_"
    forecast_suffix: str = "_mu"
    seasonal_period: int | None = None
    constraints: dict[str, float | dict[Any, float]] | None = None
    A: np.ndarray | Sequence[Sequence[float]] | None = None
    b: np.ndarray | Sequence[float] | float | None = None
    x_min: float | int | str | Sequence[float] | np.ndarray | None = None
    x_max: float | int | str | Sequence[float] | np.ndarray | None = None
    case_pack: float | int | str | Sequence[float] | np.ndarray | None = None
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None = None
    shelf_life_dist_col: str = "shelf_life_distribution"
    clt_threshold: int = 30
    holding_cost: float | str | Sequence[float] | np.ndarray | None = None
    opt_method: str = "auto"
    polish_discrete: bool = True
    raise_on_infeasible: bool = True
    policy_name: str = "newsvendor"

    def __post_init__(self) -> None:
        if self.budget is None and self.constraints is None and self.A is None:
            raise ValueError(
                "'budget' (or 'constraints' / 'A') must be provided for NewsvendorPolicy "
                "(use float('inf') if unconstrained)."
            )
        s_norm = self.solver.strip().lower()
        if s_norm not in ("exact", "kings", "forecast_kings"):
            raise ValueError(
                f"Unsupported NewsvendorPolicy solver {self.solver!r}. Choose from 'exact', 'kings', 'forecast_kings'."
            )
        if not isinstance(self.rounding, str) or self.rounding.strip().lower() not in (
            "auto",
            "ceil",
            "round",
            "none",
            "exact",
            "continuous",
        ):
            raise ValueError(
                f"Unsupported NewsvendorPolicy rounding {self.rounding!r}. Choose from 'auto', 'ceil', 'round', 'none'."
            )
        om = self.opt_method.strip().lower()
        if om not in ("auto", "oda", "lagrangian", "highs"):
            raise ValueError(
                f"Unsupported NewsvendorPolicy opt_method {self.opt_method!r}. "
                "Choose from 'auto', 'oda', 'highs', or 'lagrangian'."
            )
        if (self.A is None) != (self.b is None):
            raise ValueError("Both 'A' and 'b' must be provided together on NewsvendorPolicy.")
        if int(self.clt_threshold) < 1:
            raise ValueError("'clt_threshold' must be >= 1.")

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        from opti_stock.inventory.simulation import (
            _normalize_economic_aliases,
            _resolve_newsvendor_exact,
            _resolve_newsvendor_kings,
        )

        out = _normalize_economic_aliases(df)
        s_norm = self.solver.strip().lower()
        default_int = "ceil" if s_norm == "exact" else "round"
        eff_round = str(_effective_rounding(self.rounding, context.quantity_dtype, default_int_mode=default_int))
        eff_opt_method = self.opt_method.strip().lower()
        m_low = self.method.strip().lower()
        if eff_opt_method == "auto" and m_low in ("auto", "oda", "lagrangian", "highs"):
            eff_opt_method = m_low
        if s_norm == "exact":
            return _resolve_newsvendor_exact(
                out,
                budget=float("inf") if self.budget is None else self.budget,
                quantile_rounding=eff_round,
                target_col=context.target_col,
                dist_col=context.dist_col,
                group_cols=context.group_cols,
                constraints=self.constraints,
                A=self.A,
                b=self.b,
                x_min=self.x_min,
                x_max=self.x_max,
                case_pack=self.case_pack,
                shelf_life=self.shelf_life,
                shelf_life_dist_col=self.shelf_life_dist_col,
                clt_threshold=int(self.clt_threshold),
                holding_cost=self.holding_cost,
                opt_method=eff_opt_method,
                polish_discrete=self.polish_discrete,
                raise_on_infeasible=self.raise_on_infeasible,
            )
        return _resolve_newsvendor_kings(
            out,
            use_forecast=(s_norm == "forecast_kings"),
            budget=float("inf") if self.budget is None else self.budget,
            kings_rounding=eff_round,
            kings_window=self.window,
            kings_method=self.method,
            forecast_cols=list(self.forecast_cols) if self.forecast_cols is not None else None,
            forecast_prefix=self.forecast_prefix,
            forecast_suffix=self.forecast_suffix,
            seasonal_period=self.seasonal_period,
            context=context,
            constraints=self.constraints,
            A=self.A,
            b=self.b,
            x_min=self.x_min,
            x_max=self.x_max,
            case_pack=self.case_pack,
            shelf_life=self.shelf_life,
            shelf_life_dist_col=self.shelf_life_dist_col,
            clt_threshold=int(self.clt_threshold),
            holding_cost=self.holding_cost,
            opt_method=eff_opt_method,
            polish_discrete=self.polish_discrete,
            raise_on_infeasible=self.raise_on_infeasible,
        )


@dataclass(frozen=True)
class AutoPolicy(ReplenishmentPolicy):
    """
    Automatic policy selector: uses existing `target_inventory` if present, else `NewsvendorPolicy`
    when `budget` and economic columns exist, else `QuantilePolicy`.
    """

    service_level: float | dict[Any, float] | None = 0.95
    budget: float | dict[Any, float] | None = None
    rounding: str | dict[Any, str] = "auto"
    policy_name: str = "auto"

    def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
        from opti_stock.inventory.simulation import _normalize_economic_aliases

        out = _normalize_economic_aliases(df)
        if context.target_col in out.columns and out[context.target_col].notna().all():
            return out
        has_econ = all(c in out.columns for c in ("sell_price", "purchase_cost", "shortage_penalty"))
        if self.budget is not None and has_econ and context.dist_col in out.columns:
            nv_round = self.rounding if isinstance(self.rounding, str) else "auto"
            return NewsvendorPolicy(budget=self.budget, solver="exact", rounding=nv_round).resolve(out, context)
        if context.dist_col in out.columns:
            return QuantilePolicy(service_level=self.service_level, rounding=self.rounding).resolve(out, context)
        raise ValueError(
            f"Cannot auto-resolve '{context.target_col}': provide either '{context.target_col}' or '{context.dist_col}'."
        )


def coerce_policy(
    policy: str | ReplenishmentPolicy,
    *,
    service_level: float | dict[Any, float] | None = 0.95,
    budget: float | dict[Any, float] | None = None,
    quantile_rounding: str | dict[Any, str] = "auto",
    kings_window: int = 56,
    kings_method: str = "trailing",
    kings_rounding: str | dict[Any, str] = "auto",
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    seasonal_period: int | None = None,
) -> ReplenishmentPolicy:
    """Normalize either a :class:`ReplenishmentPolicy` instance or a legacy string name into a policy object."""
    if isinstance(policy, ReplenishmentPolicy):
        return policy
    if not isinstance(policy, str):
        raise TypeError(f"'policy' must be a str or ReplenishmentPolicy, got {type(policy).__name__}.")

    p_norm = policy.strip().lower()
    fc_tuple = tuple(forecast_cols) if forecast_cols is not None else None
    if p_norm == "auto":
        return AutoPolicy(service_level=service_level, budget=budget, rounding=quantile_rounding)
    if p_norm == "precomputed":
        return PrecomputedPolicy()
    if p_norm == "quantile":
        return QuantilePolicy(service_level=service_level, rounding=quantile_rounding)
    if p_norm == "kings":
        return KingsPolicy(
            service_level=0.95 if service_level is None else service_level,
            window=kings_window,
            method=kings_method,
            rounding=kings_rounding,
            seasonal_period=seasonal_period,
        )
    if p_norm == "forecast_kings":
        return ForecastKingsPolicy(
            service_level=0.95 if service_level is None else service_level,
            window=kings_window,
            method=kings_method,
            rounding=kings_rounding,
            forecast_cols=fc_tuple,
            forecast_prefix=forecast_prefix,
            forecast_suffix=forecast_suffix,
            seasonal_period=seasonal_period,
        )
    if p_norm == "newsvendor":
        if budget is None:
            raise ValueError("'budget' must be provided when policy='newsvendor'.")
        nv_r = quantile_rounding if isinstance(quantile_rounding, str) else "ceil"
        return NewsvendorPolicy(budget=budget, solver="exact", rounding=nv_r)
    if p_norm in ("newsvendor_kings", "newsvendor_forecast_kings"):
        if budget is None:
            raise ValueError(f"'budget' must be provided when policy='{p_norm}'.")
        if not isinstance(kings_rounding, str) or kings_rounding.strip().lower() not in (
            "auto",
            "ceil",
            "round",
            "none",
            "exact",
            "continuous",
        ):
            raise ValueError(f"kings_rounding must be 'ceil', 'round', or 'none' when policy='{p_norm}'.")
        return NewsvendorPolicy(
            budget=budget,
            solver="forecast_kings" if p_norm == "newsvendor_forecast_kings" else "kings",
            rounding=kings_rounding,
            window=kings_window,
            method=kings_method,
            forecast_cols=fc_tuple,
            forecast_prefix=forecast_prefix,
            forecast_suffix=forecast_suffix,
            seasonal_period=seasonal_period,
        )
    raise ValueError(
        f"Unsupported policy '{policy}'. Choose from 'auto', 'quantile', 'kings', "
        f"'forecast_kings', 'newsvendor', 'newsvendor_kings', 'newsvendor_forecast_kings', "
        f"'precomputed', or pass a ReplenishmentPolicy object."
    )


class ShelfLifeDepletionPolicy(ABC):
    """
    Abstract strategy for depleting age-stratified on-hand inventory cohorts during demand
    fulfillment when ``shelf_life`` is finite.

    Cohort Indexing Convention
    --------------------------
    ``cohorts`` is a 1D NumPy view of length ``L = shelf_life`` ordered from **oldest to freshest**:
    - ``cohorts[0]``: units with **1 period** of shelf life remaining (any units left in
      ``cohorts[0]`` after ``deplete(...)`` returns will **expire** at the end of the current period).
    - ``cohorts[a]``: units with ``a + 1`` periods of remaining shelf life.
    - ``cohorts[L - 1]``: freshest units (newly arrived shipments in the current period).

    Custom Policies
    ---------------
    Subclass :class:`ShelfLifeDepletionPolicy` (or pass a ``callable(cohorts, needed) -> sold``
    directly to ``shelf_life_policy=...``) to implement custom store-floor picking behavior
    (e.g., shopper freshness preference, fractional rotation, or markdown bucket depletion).
    Mutate ``cohorts`` in-place and return the total quantity ``sold``.
    """

    policy_name: str = "custom"

    @abstractmethod
    def deplete(self, cohorts: np.ndarray, needed: int | float) -> int | float:
        """Deplete up to ``needed`` units from ``cohorts`` in-place and return units ``sold``."""
        ...


@dataclass(frozen=True)
class FIFODepletionPolicy(ShelfLifeDepletionPolicy):
    """
    Default First-In, First-Out / First-Expired, First-Out (FIFO/FEFO) shelf-life depletion policy.

    Depletes oldest stock (``cohorts[0]``, ``cohorts[1]``, ...) before fresher cohorts. When selected,
    :class:`~opti_stock.inventory.simulation.InventorySimulator` executes the compiled Numba fast path.
    """

    policy_name: str = "fifo"

    def deplete(self, cohorts: np.ndarray, needed: int | float) -> int | float:
        zero = cohorts.dtype.type(0)
        if needed <= zero:
            return zero
        rem = needed
        sold = zero
        is_float = np.issubdtype(cohorts.dtype, np.floating)
        for a in range(len(cohorts)):
            avail = cohorts[a]
            if avail <= zero:
                continue
            if avail >= rem:
                cohorts[a] = avail - rem
                if is_float and cohorts[a] < 1e-12:
                    cohorts[a] = zero
                sold = sold + rem
                break
            sold = sold + avail
            rem = rem - avail
            cohorts[a] = zero
        return sold


class _CallableShelfLifeDepletionPolicy(ShelfLifeDepletionPolicy):
    """Adapter wrapping a user-supplied ``callable(cohorts, needed) -> sold``."""

    policy_name: str = "callable"

    def __init__(self, fn: Callable[[np.ndarray, int | float], int | float]):
        self._fn = fn

    def deplete(self, cohorts: np.ndarray, needed: int | float) -> int | float:
        return self._fn(cohorts, needed)


def coerce_shelf_life_policy(
    policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None,
) -> ShelfLifeDepletionPolicy:
    """
    Normalize ``shelf_life_policy`` (`None` / `'fifo'`, a :class:`ShelfLifeDepletionPolicy` subclass
    instance, or a custom ``callable(cohorts, needed) -> sold``) into a :class:`ShelfLifeDepletionPolicy`.
    """
    if policy is None:
        return FIFODepletionPolicy()
    if isinstance(policy, ShelfLifeDepletionPolicy):
        return policy
    if isinstance(policy, str):
        p_norm = policy.strip().lower()
        if p_norm in ("fifo", "fefo"):
            return FIFODepletionPolicy()
        raise ValueError(
            f"Unsupported built-in shelf_life_policy={policy!r}. Built-in default is 'fifo'; "
            "to use a custom depletion rule, pass a ShelfLifeDepletionPolicy instance or a "
            "callable(cohorts, needed) -> sold."
        )
    if callable(policy):
        return _CallableShelfLifeDepletionPolicy(policy)
    raise TypeError(
        f"'shelf_life_policy' must be 'fifo', a ShelfLifeDepletionPolicy, or a callable(cohorts, needed) -> sold, "
        f"got {type(policy).__name__}."
    )
