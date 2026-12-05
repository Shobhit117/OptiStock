"""
CatBoost multi-quantile regression for single-model multi-horizon demand forecasting.

What this module does
---------------------
Provides vectorized horizon-stacking (:class:`HorizonStackSpec`, :func:`build_stacked_horizon_frame`),
low-level training and prediction (:func:`train_catboost_quantile`, :func:`train_catboost_quantile_stacked`,
:func:`predict_catboost_quantile`), and ``.cbm`` + JSON persistence (:class:`CatBoostQuantileModel`)
for CatBoost ``MultiQuantile`` models.

How the Single Global Multi-Horizon Model Works
-----------------------------------------------
Instead of training ``H`` separate GBDT ensembles (one per ``target_t_plus_0 .. target_t_plus_{H-1}``),
all ``H`` forecast horizons are stacked into a single unified training panel:
1. **Target-day covariate alignment**: Future-known covariate families (``<feat>`` at ``h=0`` and
   ``<feat>_lag_minus_<h>`` at ``h=1..H-1``, such as ``sell_price``, ``is_event``, ``snap``,
   ``event_type``, ``day_of_month``) are collapsed into a single target-day column ``<feat>(t + h)``.
2. **Exact target-day relative deviations**: Relative rolling deviations ``<feat>_rel_<w>``
   (such as ``sell_price_rel_28``) are shifted from origin ``t`` to target day ``t + h`` via
   ``<feat>(t + h) - <feat>(t) + <feat>_rel_<w>(t)``.
3. **Target-day weekday alignment**: Integer-coded origin ``wday`` (``1..7`` or ``0..6``) is
   shifted directly to target day ``t + h`` via ``((wday - base + h) % 7) + base`` so a single
   tree split captures day-of-week seasonality across all ``H`` horizons simultaneously.
4. **Explicit horizon features**: Continuous ``horizon`` (``0 .. H-1``) and ``horizon_mod_7``
   (``h % 7``) allow oblivious trees to expand predictive quantile intervals smoothly as forecast
   lead time increases while sharing statistical strength across all horizons and SKUs.

The legacy 14-model per-horizon implementation is preserved in
:class:`probabilistic_modeling.models.legacy.LegacyPerHorizonCatBoostForecaster`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from probabilistic_modeling.distributions.quantile import rearrange_quantiles, validate_quantile_levels
from probabilistic_modeling.time_granularity import parse_time_granularity

if TYPE_CHECKING:
    from probabilistic_modeling.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)

GLOBAL_MODEL_KEY = "__global__"

# Default hyperparameters for CatBoostRegressor when training MultiQuantile models.
# `allow_writing_files=False` prevents CatBoost from creating `catboost_info/` directories on disk.
DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 1000,
    "learning_rate": 0.1,
    "depth": 8,
    "l2_leaf_reg": 3.0,
    "one_hot_max_size": 16,
    "early_stopping_rounds": 50,
    "random_seed": 42,
    "thread_count": -1,
    "verbose": 100,
    "allow_writing_files": False,
}


def multiquantile_loss(quantiles: list[float] | tuple[float, ...] | np.ndarray) -> str:
    """
    Format the CatBoost loss-function string ``"MultiQuantile:alpha=0.05,0.1,..."`` after
    validating that ``quantiles`` are strictly increasing in ``(0, 1)``.
    """
    levels = validate_quantile_levels(quantiles)
    return "MultiQuantile:alpha=" + ",".join(f"{q:g}" for q in levels)


def _is_clean_str_categorical(s: pd.Series) -> bool:
    """Return True if ``s`` is a ``pd.Categorical`` with string/object categories and no ``-1`` (NaN) codes."""
    if not isinstance(s.dtype, pd.CategoricalDtype):
        return False
    cats_dtype = s.cat.categories.dtype
    if not (cats_dtype == object or isinstance(cats_dtype, pd.StringDtype)):
        return False
    codes = s.cat.codes.to_numpy(copy=False)
    return bool(len(codes) == 0 or codes.min() >= 0)


def prepare_features(df: pd.DataFrame, feature_cols: list[str], cat_feature_cols: list[str]) -> pd.DataFrame:
    """
    Select numerical (``feature_cols``) and categorical (``cat_feature_cols``) columns from ``df``
    and ensure categorical columns are ``catboost.Pool``-compatible (preserving zero-copy string
    ``pd.Categorical`` columns when already clean, otherwise casting to ``str``).
    """
    cols = feature_cols + cat_feature_cols
    needs_cast = [c for c in cat_feature_cols if not _is_clean_str_categorical(df[c])]
    if not needs_cast and list(df.columns) == cols:
        return df
    X = df[cols].copy()
    for col in needs_cast:
        X[col] = X[col].astype(str)
    return X


def _encode_cat_series_fast(s: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """
    Encode an origin series ``s`` (length ``N``) once into nonnegative ``int32`` codes and a
    unique string ``pd.Index`` of categories so stacked ``(N * H)`` categorical columns can be
    built via ``pd.Categorical.from_codes`` without allocating ``N * H`` Python strings.
    """
    if isinstance(s.dtype, pd.CategoricalDtype):
        str_cats = pd.Index([str(c) for c in s.cat.categories], dtype="object")
        if str_cats.is_unique:
            codes = s.cat.codes.to_numpy(dtype=np.int32, copy=True)
            if len(codes) > 0 and codes.min() < 0:
                if "__missing__" in str_cats:
                    miss_code = int(str_cats.get_loc("__missing__"))
                else:
                    miss_code = len(str_cats)
                    str_cats = str_cats.append(pd.Index(["__missing__"], dtype="object"))
                codes[codes < 0] = miss_code
            return codes, str_cats

    codes_raw, uniques = pd.factorize(s.astype(str), sort=False)
    codes = np.asarray(codes_raw, dtype=np.int32)
    cats = pd.Index(uniques, dtype="object")
    if len(codes) > 0 and codes.min() < 0:
        miss_code = len(cats)
        cats = cats.append(pd.Index(["__missing__"], dtype="object"))
        codes = codes.copy()
        codes[codes < 0] = miss_code
    return codes, cats


def _infer_wday_base(s: pd.Series) -> int | None:
    """
    Detect whether ``wday`` uses ``0..6`` (ISO/Pandas) or ``1..7`` (M5) integer weekday coding.
    Returns ``0``, ``1``, or ``None`` (when ``wday`` uses string names like ``'Mon'``).
    """
    vals = s.dropna()
    if len(vals) == 0:
        return None
    if isinstance(vals.dtype, pd.CategoricalDtype):
        raw = vals.cat.categories
    else:
        raw = pd.unique(vals)
    num = pd.to_numeric(pd.Series(raw), errors="coerce")
    if num.isna().any():
        return None
    arr = num.to_numpy(dtype=np.float64)
    if not np.all(np.floor(arr) == arr):
        return None
    iarr = arr.astype(int)
    lo, hi = int(iarr.min()), int(iarr.max())
    if lo >= 0 and hi <= 6 and (lo == 0 or hi == 6):
        return 0
    if lo >= 1 and hi <= 7:
        return 1
    return None


@dataclass
class HorizonStackSpec:
    """
    Serializable specification describing how wide multi-horizon panel features are collapsed
    and aligned into a single stacked ``(origin_row, horizon)`` design matrix.
    """

    target_cols: list[str]
    target_offsets: list[int]
    origin_num_cols: list[str]
    origin_cat_cols: list[str]
    aligned_num_families: dict[str, dict[int, str]] = field(default_factory=dict)
    aligned_cat_families: dict[str, dict[int, str]] = field(default_factory=dict)
    aligned_rel_adjustments: dict[str, str] = field(default_factory=dict)
    wday_base: int | None = None
    uncollapsed_lead_horizons: dict[str, int] = field(default_factory=dict)
    restrict_future_leads: bool = False
    freq: str = "D"
    period_col: str | None = None

    @property
    def horizon_mod_periods(self) -> tuple[int, ...]:
        """Seasonal modulo periods attached alongside ``horizon`` (`(7,)` for daily, `(24, 168)` for hourly, etc.)."""
        return parse_time_granularity(self.freq).seasonal_periods

    @property
    def stacked_num_cols(self) -> list[str]:
        """Ordered numerical feature names fed to the global multi-horizon CatBoost model."""
        return [
            *self.origin_num_cols,
            *self.aligned_num_families.keys(),
            "horizon",
            *(f"horizon_mod_{sp}" for sp in self.horizon_mod_periods),
        ]

    @property
    def stacked_cat_cols(self) -> list[str]:
        """Ordered categorical feature names fed to the global multi-horizon CatBoost model."""
        return [
            *self.origin_cat_cols,
            *self.aligned_cat_families.keys(),
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize ``HorizonStackSpec`` to a JSON-compatible dictionary."""
        d: dict[str, Any] = {
            "target_cols": list(self.target_cols),
            "target_offsets": [int(h) for h in self.target_offsets],
            "origin_num_cols": list(self.origin_num_cols),
            "origin_cat_cols": list(self.origin_cat_cols),
            "aligned_num_families": {
                base: {str(h): col for h, col in hmap.items()}
                for base, hmap in self.aligned_num_families.items()
            },
            "aligned_cat_families": {
                base: {str(h): col for h, col in hmap.items()}
                for base, hmap in self.aligned_cat_families.items()
            },
            "aligned_rel_adjustments": dict(self.aligned_rel_adjustments),
            "wday_base": self.wday_base,
            "uncollapsed_lead_horizons": {
                col: int(h) for col, h in self.uncollapsed_lead_horizons.items()
            },
            "restrict_future_leads": bool(self.restrict_future_leads),
        }
        if self.freq != "D":
            d["freq"] = self.freq
        if self.period_col is not None and self.freq != "D":
            d["period_col"] = self.period_col
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HorizonStackSpec":
        """Reconstruct a ``HorizonStackSpec`` from a JSON dictionary."""
        return cls(
            target_cols=list(data["target_cols"]),
            target_offsets=[int(h) for h in data["target_offsets"]],
            origin_num_cols=list(data["origin_num_cols"]),
            origin_cat_cols=list(data["origin_cat_cols"]),
            aligned_num_families={
                base: {int(h): col for h, col in hmap.items()}
                for base, hmap in data.get("aligned_num_families", {}).items()
            },
            aligned_cat_families={
                base: {int(h): col for h, col in hmap.items()}
                for base, hmap in data.get("aligned_cat_families", {}).items()
            },
            aligned_rel_adjustments=dict(data.get("aligned_rel_adjustments", {})),
            wday_base=data.get("wday_base"),
            uncollapsed_lead_horizons={
                col: int(h) for col, h in data.get("uncollapsed_lead_horizons", {}).items()
            },
            restrict_future_leads=bool(data.get("restrict_future_leads", False)),
            freq=parse_time_granularity(data.get("freq", "D")).freq,
            period_col=data.get("period_col"),
        )

    @classmethod
    def from_time_series(
        cls,
        ts: "DiscreteTimeSeries",
        feature_cols: list[str],
        cat_cols: list[str],
        restrict_future_leads: bool = False,
    ) -> "HorizonStackSpec":
        """
        Inspect ``ts`` to discover all horizon-aligned covariate families (``<base>`` +
        ``<base>_lag_minus_<h>``), relative deviation columns (``<base>_rel_<w>``), and
        integer weekday encodings so stacked horizons receive exact target-day covariates.
        """
        target_cols = list(ts.target_cols)
        target_offsets = [int(ts._target_offset(t)) for t in target_cols]
        pos_offsets = [h for h in target_offsets if h > 0]
        df_cols_set = set(ts.df.columns)
        num_set = set(feature_cols)
        cat_set = set(cat_cols)

        aligned_num_families: dict[str, dict[int, str]] = {}
        consumed_num: set[str] = set()
        if pos_offsets:
            for col in feature_cols:
                if "_lag_minus_" in col or col in consumed_num:
                    continue
                lead_map: dict[int, str] = {}
                complete = True
                for h in target_offsets:
                    cand = col if h == 0 else f"{col}_lag_minus_{h}"
                    if cand in num_set or cand in df_cols_set:
                        lead_map[h] = cand
                    else:
                        complete = False
                        break
                if complete:
                    aligned_num_families[col] = lead_map
                    consumed_num.update(lead_map.values())

        aligned_cat_families: dict[str, dict[int, str]] = {}
        consumed_cat: set[str] = set()
        if pos_offsets:
            for col in cat_cols:
                if "_lag_minus_" in col or col in consumed_cat:
                    continue
                lead_map = {}
                complete = True
                for h in target_offsets:
                    cand = col if h == 0 else f"{col}_lag_minus_{h}"
                    if cand in cat_set or cand in df_cols_set:
                        lead_map[h] = cand
                    else:
                        complete = False
                        break
                if complete:
                    aligned_cat_families[col] = lead_map
                    consumed_cat.update(lead_map.values())

        origin_num_cols = [c for c in feature_cols if c not in consumed_num]
        origin_cat_cols = [c for c in cat_cols if c not in consumed_cat]

        aligned_rel_adjustments: dict[str, str] = {}
        for base_col in aligned_num_families:
            prefix = f"{base_col}_rel_"
            for num_col in origin_num_cols:
                if num_col.startswith(prefix):
                    aligned_rel_adjustments[num_col] = base_col

        gran = parse_time_granularity(getattr(ts, "freq", "D"))
        wday_base: int | None = None
        if "wday" in origin_cat_cols and "wday" in ts.df.columns:
            if gran.is_daily:
                wday_base = _infer_wday_base(ts.df["wday"])
            elif gran.is_subdaily and gran.step_seconds is not None and ts.period_col in ts.df.columns:
                p_ser = ts.df[ts.period_col]
                p_dtype = p_ser.cat.categories.dtype if isinstance(p_ser.dtype, pd.CategoricalDtype) else p_ser.dtype
                if pd.api.types.is_datetime64_any_dtype(p_dtype):
                    wday_base = _infer_wday_base(ts.df["wday"])

        uncollapsed_lead_horizons: dict[str, int] = {}
        future_map = getattr(ts, "future_lead_horizon_map", {}) or {}
        for col, lead_h in future_map.items():
            if col in origin_num_cols or col in origin_cat_cols:
                uncollapsed_lead_horizons[col] = int(lead_h)

        return cls(
            target_cols=target_cols,
            target_offsets=target_offsets,
            origin_num_cols=origin_num_cols,
            origin_cat_cols=origin_cat_cols,
            aligned_num_families=aligned_num_families,
            aligned_cat_families=aligned_cat_families,
            aligned_rel_adjustments=aligned_rel_adjustments,
            wday_base=wday_base,
            uncollapsed_lead_horizons=uncollapsed_lead_horizons,
            restrict_future_leads=bool(restrict_future_leads),
            freq=gran.freq,
            period_col=ts.period_col if not gran.is_daily else None,
        )


def build_stacked_horizon_frame(
    df: pd.DataFrame,
    stack_spec: HorizonStackSpec,
    row_indices_per_horizon: list[np.ndarray],
    include_targets: bool = False,
    weight_col: str | None = "sample_weight",
    weight_scales_per_horizon: list[np.ndarray | None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray | None]:
    """
    Construct the stacked ``(total_rows, n_stacked_features)`` DataFrame across all horizons
    in ``stack_spec`` using vectorized ``float32`` numerical slicing and zero-copy
    ``pd.Categorical`` integer-code indexing.

    Parameters
    ----------
    df : pd.DataFrame
        Unstacked panel DataFrame of shape ``(N, ...)``.
    stack_spec : HorizonStackSpec
        Column alignment specification built during ``fit()``.
    row_indices_per_horizon : list[np.ndarray]
        List of ``H`` 1D integer positional index arrays into ``df`` (one per target horizon).
    include_targets : bool, default False
        When True, also extracts the stacked target vector ``y`` (``float64``) and optional
        observation weights ``w`` (``float64``).

    Returns
    -------
    X_stacked : pd.DataFrame
        Stacked feature DataFrame with columns ``stack_spec.stacked_num_cols + stack_spec.stacked_cat_cols``.
    y_stacked : np.ndarray | None
        1D ``float64`` target array when ``include_targets=True``, else ``None``.
    w_stacked : np.ndarray | None
        1D ``float64`` weight array when ``include_targets=True`` and ``weight_col`` is in ``df``, else ``None``.
    """
    lengths = [len(idx) for idx in row_indices_per_horizon]
    total_rows = int(sum(lengths))
    s_num_cols = stack_spec.stacked_num_cols
    s_cat_cols = stack_spec.stacked_cat_cols

    if total_rows == 0:
        empty_cols: dict[str, Any] = {c: np.empty(0, dtype=np.float32) for c in s_num_cols}
        for c in s_cat_cols:
            empty_cols[c] = pd.Categorical.from_codes(
                np.empty(0, dtype=np.int32), categories=pd.Index([], dtype="object")
            )
        return (
            pd.DataFrame(empty_cols),
            (np.empty(0, dtype=np.float64) if include_targets else None),
            None,
        )

    slices: list[tuple[int, int]] = []
    cursor = 0
    for ln in lengths:
        slices.append((cursor, cursor + ln))
        cursor += ln

    nonempty_parts = [idx for idx in row_indices_per_horizon if len(idx) > 0]
    all_row_idx = (
        nonempty_parts[0]
        if len(nonempty_parts) == 1
        else np.concatenate(nonempty_parts)
    )

    columns_dict: dict[str, Any] = {}

    # 1. Origin numerical columns (extracted as a contiguous float32 block, sliced once):
    if stack_spec.origin_num_cols:
        orig_mat = df[stack_spec.origin_num_cols].to_numpy(dtype=np.float32, copy=False)
        stacked_orig = orig_mat[all_row_idx]
        for j, col in enumerate(stack_spec.origin_num_cols):
            col_arr = stacked_orig[:, j]
            if stack_spec.restrict_future_leads and col in stack_spec.uncollapsed_lead_horizons:
                req_h = stack_spec.uncollapsed_lead_horizons[col]
                col_arr = col_arr.copy()
                for (st, en), h_val in zip(slices, stack_spec.target_offsets):
                    if st < en and h_val < req_h:
                        col_arr[st:en] = np.nan
            columns_dict[col] = col_arr

    # 2. Collapsed horizon-aligned numerical families (<base> at h=0, <base>_lag_minus_<h> at h>0):
    for base_col, h_to_col in stack_spec.aligned_num_families.items():
        arr = np.empty(total_rows, dtype=np.float32)
        for (st, en), idx_k, h_val in zip(slices, row_indices_per_horizon, stack_spec.target_offsets):
            if st < en:
                src_col = h_to_col[h_val]
                src_vals = df[src_col].to_numpy(dtype=np.float32, copy=False)
                arr[st:en] = src_vals[idx_k]
        columns_dict[base_col] = arr

    # 3. Shift relative rolling features (<base>_rel_<w>) from origin t to target day t+h:
    for rel_col, base_col in stack_spec.aligned_rel_adjustments.items():
        if rel_col in columns_dict and base_col in columns_dict and base_col in df.columns:
            origin_base_vals = df[base_col].to_numpy(dtype=np.float32, copy=False)[all_row_idx]
            columns_dict[rel_col] = columns_dict[rel_col] + (columns_dict[base_col] - origin_base_vals)

    # 4. Explicit horizon features:
    mod_periods = stack_spec.horizon_mod_periods
    horizon_arr = np.empty(total_rows, dtype=np.float32)
    mod_arrs = {sp: np.empty(total_rows, dtype=np.float32) for sp in mod_periods}
    for (st, en), h_val in zip(slices, stack_spec.target_offsets):
        if st < en:
            horizon_arr[st:en] = np.float32(h_val)
            for sp in mod_periods:
                mod_arrs[sp][st:en] = np.float32(h_val % sp)
    columns_dict["horizon"] = horizon_arr
    for sp in mod_periods:
        columns_dict[f"horizon_mod_{sp}"] = mod_arrs[sp]

    # 5. Origin categorical columns (with target-day weekday shift for integer `wday`):
    gran = parse_time_granularity(stack_spec.freq)
    for col in stack_spec.origin_cat_cols:
        if col == "wday" and stack_spec.wday_base is not None:
            wbase = stack_spec.wday_base
            s_wday = df[col]
            if isinstance(s_wday.dtype, pd.CategoricalDtype):
                cat_nums = pd.to_numeric(pd.Series(s_wday.cat.categories), errors="coerce").fillna(wbase).to_numpy(dtype=np.int32)
                raw_codes = s_wday.cat.codes.to_numpy(dtype=np.int32, copy=False)
                wday_int = np.where(raw_codes >= 0, cat_nums[np.maximum(raw_codes, 0)], wbase)
            else:
                wday_int = pd.to_numeric(s_wday, errors="coerce").fillna(wbase).to_numpy(dtype=np.int32)
            shifted_codes = np.empty(total_rows, dtype=np.int32)
            p_col = stack_spec.period_col
            if (
                not gran.is_daily
                and gran.is_subdaily
                and gran.step_seconds is not None
                and p_col is not None
                and p_col in df.columns
            ):
                p_ser = df[p_col]
                if isinstance(p_ser.dtype, pd.CategoricalDtype):
                    p_ser = p_ser.astype(p_ser.cat.categories.dtype)
                origin_sec = pd.DatetimeIndex(p_ser).to_numpy(dtype="datetime64[s]").astype(np.int64)
                origin_day = np.floor_divide(origin_sec, 86400)
                step_s = int(gran.step_seconds)
                for (st, en), idx_k, h_val in zip(slices, row_indices_per_horizon, stack_spec.target_offsets):
                    if st < en:
                        day_shift = np.floor_divide(origin_sec[idx_k] + int(h_val) * step_s, 86400) - origin_day[idx_k]
                        shifted_codes[st:en] = (wday_int[idx_k] - wbase + day_shift.astype(np.int32)) % 7
            else:
                for (st, en), idx_k, h_val in zip(slices, row_indices_per_horizon, stack_spec.target_offsets):
                    if st < en:
                        shifted_codes[st:en] = (wday_int[idx_k] - wbase + h_val) % 7
            wday_cats = pd.Index([str(wbase + j) for j in range(7)], dtype="object")
            columns_dict[col] = pd.Categorical.from_codes(shifted_codes, categories=wday_cats)
        else:
            codes_n, cats = _encode_cat_series_fast(df[col])
            stacked_codes = codes_n[all_row_idx]
            if stack_spec.restrict_future_leads and col in stack_spec.uncollapsed_lead_horizons:
                req_h = stack_spec.uncollapsed_lead_horizons[col]
                if "__future_masked__" in cats:
                    mask_code = int(cats.get_loc("__future_masked__"))
                else:
                    mask_code = len(cats)
                    cats = cats.append(pd.Index(["__future_masked__"], dtype="object"))
                stacked_codes = stacked_codes.copy()
                for (st, en), h_val in zip(slices, stack_spec.target_offsets):
                    if st < en and h_val < req_h:
                        stacked_codes[st:en] = mask_code
            columns_dict[col] = pd.Categorical.from_codes(stacked_codes, categories=cats)

    # 6. Collapsed horizon-aligned categorical families (e.g. `event_type` + `event_type_lag_minus_1..13`):
    for base_col, h_to_col in stack_spec.aligned_cat_families.items():
        encoded_per_col: dict[str, tuple[np.ndarray, pd.Index]] = {}
        all_cat_lists: list[pd.Index] = []
        for src_col in dict.fromkeys(h_to_col.values()):
            c_arr, c_idx = _encode_cat_series_fast(df[src_col])
            encoded_per_col[src_col] = (c_arr, c_idx)
            all_cat_lists.append(c_idx)
        unified_cats = all_cat_lists[0]
        for extra_idx in all_cat_lists[1:]:
            unified_cats = unified_cats.union(extra_idx, sort=False)
        unified_cats = pd.Index(unified_cats, dtype="object")

        remapped_per_col: dict[str, np.ndarray] = {}
        for src_col, (c_arr, c_idx) in encoded_per_col.items():
            if c_idx.equals(unified_cats):
                remapped_per_col[src_col] = c_arr
            else:
                lut = unified_cats.get_indexer(c_idx).astype(np.int32)
                remapped_per_col[src_col] = lut[c_arr]

        stacked_cat_codes = np.empty(total_rows, dtype=np.int32)
        for (st, en), idx_k, h_val in zip(slices, row_indices_per_horizon, stack_spec.target_offsets):
            if st < en:
                src_col = h_to_col[h_val]
                stacked_cat_codes[st:en] = remapped_per_col[src_col][idx_k]
        columns_dict[base_col] = pd.Categorical.from_codes(stacked_cat_codes, categories=unified_cats)

    ordered_cols = {c: columns_dict[c] for c in (s_num_cols + s_cat_cols)}
    X_stacked = pd.DataFrame(ordered_cols, copy=False)

    if not include_targets:
        return X_stacked, None, None

    y_stacked = np.empty(total_rows, dtype=np.float64)
    for (st, en), idx_k, t_col in zip(slices, row_indices_per_horizon, stack_spec.target_cols):
        if st < en:
            y_vals = df[t_col].to_numpy(dtype=np.float64, copy=False)
            y_stacked[st:en] = y_vals[idx_k]

    w_stacked: np.ndarray | None = None
    has_orig_w = weight_col is not None and weight_col in df.columns
    has_scales = weight_scales_per_horizon is not None and any(
        sc is not None for sc in weight_scales_per_horizon
    )
    if has_orig_w or has_scales:
        if has_orig_w:
            w_orig = df[weight_col].to_numpy(dtype=np.float64, copy=False)
            w_stacked = w_orig[all_row_idx].copy()
        else:
            w_stacked = np.ones(total_rows, dtype=np.float64)
        if has_scales and weight_scales_per_horizon is not None:
            for (st, en), sc in zip(slices, weight_scales_per_horizon):
                if st < en and sc is not None:
                    w_stacked[st:en] *= sc

    return X_stacked, y_stacked, w_stacked


def stacked_fit_valid_indices(
    group_df: pd.DataFrame,
    group_pos_arr: np.ndarray,
    stack_spec: HorizonStackSpec,
    test_start_pos: int,
    num_valid_periods: int | None = None,
    stacked_zero_subsample_frac: float = 1.0,
    horizon_subsample_frac: float = 1.0,
    base_seed: int = 42,
    weight_col: str | None = "sample_weight",
    *,
    num_valid_days: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[np.ndarray]]:
    """
    Compute leak-free per-horizon training / validation row indices for a stacked multi-horizon panel.

    For each horizon ``h`` the realization period is ``target_pos = group_pos + h``:
    - Validation pairs: ``test_start_pos - num_valid_periods <= target_pos < test_start_pos``.
    - Training pairs: ``target_pos < test_start_pos - num_valid_periods``.

    Training pairs are optionally thinned by staggered Horvitz-Thompson zero-target striding
    (all positive targets kept; every ``1 / stacked_zero_subsample_frac``-th zero target kept with
    a horizon-dependent offset and reweighted so the total zero weight is preserved) and by uniform
    ``horizon_subsample_frac`` subsampling.

    Returns
    -------
    fit_idx_per_h, fit_wscale_per_h, val_idx_per_h
        Positional indices into ``group_df`` per horizon, optional per-row weight multipliers for
        the training pairs, and validation indices per horizon.
    """
    eff_valid = int(num_valid_days) if num_valid_days is not None else int(num_valid_periods or 0)
    n_horizons = len(stack_spec.target_cols)
    group_sw_arr = (
        group_df[weight_col].to_numpy(dtype=np.float64, copy=False)
        if weight_col is not None and weight_col in group_df.columns
        else None
    )
    fit_idx_per_h: list[np.ndarray] = []
    fit_wscale_per_h: list[np.ndarray | None] = []
    val_idx_per_h: list[np.ndarray] = []
    for h_idx, (target, h_offset) in enumerate(zip(stack_spec.target_cols, stack_spec.target_offsets)):
        target_pos = group_pos_arr + int(h_offset)
        not_na = group_df[target].notna().to_numpy(copy=False)
        has_target = not_na & (target_pos < test_start_pos)
        if eff_valid > 0:
            valid_mask = has_target & (target_pos >= test_start_pos - eff_valid)
        else:
            valid_mask = np.zeros_like(has_target, dtype=bool)
        fit_mask = has_target & ~valid_mask

        f_idx = np.flatnonzero(fit_mask)
        w_scale_h: np.ndarray | None = None

        if n_horizons > 1 and stacked_zero_subsample_frac < 1.0 and len(f_idx) > 500:
            y_h = group_df[target].to_numpy(dtype=np.float64, copy=False)[f_idx]
            pos_local = np.flatnonzero(y_h > 0.0)
            zero_local = np.flatnonzero(y_h <= 0.0)
            stride = max(1, int(round(1.0 / stacked_zero_subsample_frac)))
            if stride > 1 and len(zero_local) >= stride * 20:
                offset = h_idx % stride
                kept_zero_local = zero_local[offset::stride]
                if group_sw_arr is not None:
                    w_f = group_sw_arr[f_idx]
                    tot_zw = float(w_f[zero_local].sum())
                    kept_zw = float(w_f[kept_zero_local].sum())
                else:
                    tot_zw = float(len(zero_local))
                    kept_zw = float(len(kept_zero_local))
                z_mult = tot_zw / max(kept_zw, 1e-12)

                merged_local = np.concatenate([pos_local, kept_zero_local])
                order = np.argsort(merged_local, kind="mergesort")
                raw_scales = np.concatenate(
                    [
                        np.ones(len(pos_local), dtype=np.float64),
                        np.full(len(kept_zero_local), z_mult, dtype=np.float64),
                    ]
                )
                f_idx = f_idx[merged_local[order]]
                w_scale_h = raw_scales[order]

        if horizon_subsample_frac < 1.0 and len(f_idx) > 500:
            n_keep = max(500, int(round(len(f_idx) * horizon_subsample_frac)))
            if n_keep < len(f_idx):
                rng_h = np.random.default_rng(base_seed + 1009 * h_idx)
                pick = np.sort(rng_h.choice(len(f_idx), size=n_keep, replace=False))
                f_idx = f_idx[pick]
                if w_scale_h is not None:
                    w_scale_h = w_scale_h[pick]

        fit_idx_per_h.append(f_idx)
        fit_wscale_per_h.append(w_scale_h)
        val_idx_per_h.append(np.flatnonzero(valid_mask))
    return fit_idx_per_h, fit_wscale_per_h, val_idx_per_h


@dataclass
class GPUQuantileEnsemble:
    """
    GPU-accelerated multi-quantile wrapper over ``K`` single-quantile ``CatBoostRegressor``
    models trained with ``loss_function="Quantile:alpha=<q>"`` on a shared quantized ``Pool``.

    Why this exists
    ---------------
    CatBoost's CUDA backend does not implement ``MultiQuantile`` on GPU (raising
    ``CatBoostError: optimization scheme is not supported for GPU learning Loss=MultiQuantile``),
    whereas single-quantile ``Quantile:alpha=<q>`` is natively CUDA-accelerated and reuses the
    quantized feature/CTR histograms cached on ``train_pool`` and ``eval_pool`` across all ``K``
    quantile fits—yielding a ~10x-15x training speedup on large multi-million-row panels while
    providing dedicated tree splits per quantile level.
    """

    quantiles: tuple[float, ...]
    models: list[Any]

    @property
    def feature_names_(self) -> list[str]:
        return list(self.models[0].feature_names_) if self.models else []

    def predict(self, data: Any) -> np.ndarray:
        cols = [np.asarray(m.predict(data), dtype=float).ravel() for m in self.models]
        return np.column_stack(cols) if cols else np.empty((0, 0), dtype=float)

    def get_best_iteration(self) -> int:
        iters = [int(it) for m in self.models if (it := m.get_best_iteration()) is not None]
        return int(round(float(np.mean(iters)))) if iters else 0

    def get_feature_importance(self) -> np.ndarray:
        if not self.models:
            return np.empty(0, dtype=float)
        return np.mean([ np.asarray(m.get_feature_importance(), dtype=float) for m in self.models ], axis=0)


def _is_gpu_task(model_params: dict[str, Any]) -> bool:
    return str(model_params.get("task_type", "CPU")).strip().upper() == "GPU"


def _fit_gpu_quantile_ensemble(
    train_pool: Any,
    eval_pool: Any | None,
    quantiles: list[float] | tuple[float, ...],
    model_params: dict[str, Any],
) -> GPUQuantileEnsemble:
    from catboost import CatBoostRegressor

    levels = validate_quantile_levels(quantiles)
    gpu_base = {k: v for k, v in model_params.items() if k not in ("loss_function", "eval_metric")}
    # Enforce Plain boosting + Exact weighted leaf quantiles by default on GPU: otherwise CatBoost GPU
    # falls back to Ordered boosting + 1-step Gradient leaf updates on medium panels, which severely
    # distorts extreme quantiles (e.g. q=0.99) and caps high-velocity leaf values. Also default
    # max_ctr_complexity=1 to avoid redundant multi-way online CTR combinations across K quantile fits.
    gpu_base.setdefault("boosting_type", "Plain")
    gpu_base.setdefault("leaf_estimation_method", "Exact")
    gpu_base.setdefault("max_ctr_complexity", 1)
    # Suppress repetitive per-tree console spam across 13 quantiles while keeping training fast:
    gpu_base["verbose"] = 0
    fitted: list[Any] = []
    for q in levels:
        q_params = {**gpu_base, "loss_function": f"Quantile:alpha={q:g}"}
        m = CatBoostRegressor(**q_params)
        m.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
        fitted.append(m)
    return GPUQuantileEnsemble(quantiles=levels, models=fitted)


def train_catboost_quantile_stacked(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    quantiles: list[float] | tuple[float, ...],
    w_train: np.ndarray | None = None,
    X_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    w_eval: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
):
    """
    Fit a single global multi-horizon ``CatBoostRegressor`` with ``MultiQuantile`` loss (CPU)
    or a shared-Pool :class:`GPUQuantileEnsemble` (when ``task_type="GPU"``) on a pre-stacked
    ``(X_train, y_train)`` panel and optional temporal validation set ``(X_eval, y_eval)``.
    """
    from catboost import CatBoostRegressor, Pool

    model_params = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    has_eval = X_eval is not None and y_eval is not None and len(X_eval) > 0
    if not has_eval:
        model_params.pop("early_stopping_rounds", None)

    is_gpu = _is_gpu_task(model_params)
    y_tr_lbl = y_train
    y_ev_lbl = y_eval
    if is_gpu:
        # Break massive zero-target tie blocks (e.g. >3M zeros at q=0.05) that trigger an out-of-bounds
        # segmented radix-sort access (CUDA error 700) inside CatBoost's GPU Exact leaf estimator.
        rng_tb = np.random.default_rng(int(model_params.get("random_seed", 42)))
        y_tr_lbl = np.asarray(y_train, dtype=np.float32) + rng_tb.uniform(0.0, 1e-4, size=len(y_train)).astype(np.float32)
        if has_eval and y_eval is not None:
            y_ev_lbl = np.asarray(y_eval, dtype=np.float32) + rng_tb.uniform(0.0, 1e-4, size=len(y_eval)).astype(np.float32)

    train_pool = Pool(
        prepare_features(X_train, feature_cols, cat_feature_cols),
        label=y_tr_lbl,
        cat_features=cat_feature_cols,
        weight=w_train,
    )
    eval_pool = None
    if has_eval:
        eval_pool = Pool(
            prepare_features(X_eval, feature_cols, cat_feature_cols),
            label=y_ev_lbl,
            cat_features=cat_feature_cols,
            weight=w_eval,
        )

    if is_gpu:
        return _fit_gpu_quantile_ensemble(train_pool, eval_pool, quantiles, model_params)

    model_params["loss_function"] = multiquantile_loss(quantiles)
    model = CatBoostRegressor(**model_params)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
    return model


def train_catboost_quantile(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    target_col: str,
    quantiles: list[float] | tuple[float, ...],
    eval_df: pd.DataFrame | None = None,
    params: dict[str, Any] | None = None,
    weight_col: str | None = "sample_weight",
):
    """
    Fit a ``CatBoostRegressor`` with ``MultiQuantile`` loss (CPU) or :class:`GPUQuantileEnsemble`
    (GPU) for a single target column ``target_col``.
    """
    from catboost import CatBoostRegressor, Pool

    model_params = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    if eval_df is None or eval_df.empty:
        model_params.pop("early_stopping_rounds", None)

    train_weights = (
        train_df[weight_col].to_numpy(dtype=float)
        if (weight_col is not None and weight_col in train_df.columns)
        else None
    )
    is_gpu = _is_gpu_task(model_params)
    y_tr_arr = train_df[target_col].to_numpy(dtype=np.float32 if is_gpu else float)
    if is_gpu:
        rng_tb = np.random.default_rng(int(model_params.get("random_seed", 42)))
        y_tr_arr = y_tr_arr + rng_tb.uniform(0.0, 1e-4, size=len(y_tr_arr)).astype(np.float32)

    train_pool = Pool(
        prepare_features(train_df, feature_cols, cat_feature_cols),
        label=y_tr_arr,
        cat_features=cat_feature_cols,
        weight=train_weights,
    )
    eval_pool = None
    if eval_df is not None and not eval_df.empty:
        eval_weights = (
            eval_df[weight_col].to_numpy(dtype=float)
            if (weight_col is not None and weight_col in eval_df.columns)
            else None
        )
        y_ev_arr = eval_df[target_col].to_numpy(dtype=np.float32 if is_gpu else float)
        if is_gpu:
            y_ev_arr = y_ev_arr + rng_tb.uniform(0.0, 1e-4, size=len(y_ev_arr)).astype(np.float32)
        eval_pool = Pool(
            prepare_features(eval_df, feature_cols, cat_feature_cols),
            label=y_ev_arr,
            cat_features=cat_feature_cols,
            weight=eval_weights,
        )

    if is_gpu:
        return _fit_gpu_quantile_ensemble(train_pool, eval_pool, quantiles, model_params)

    model_params["loss_function"] = multiquantile_loss(quantiles)
    model = CatBoostRegressor(**model_params)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
    return model


def predict_catboost_quantile(
    model, df: pd.DataFrame, feature_cols: list[str], cat_feature_cols: list[str]
) -> np.ndarray:
    """
    Predict all quantiles for ``df`` using a fitted ``CatBoostRegressor`` and apply
    :func:`rearrange_quantiles` so the returned ``(n_obs, n_quantiles)`` matrix is guaranteed
    monotonically non-decreasing and non-negative.
    """
    from catboost import Pool

    if len(df) == 0:
        return np.empty((0, 0), dtype=float)
    pool = Pool(prepare_features(df, feature_cols, cat_feature_cols), cat_features=cat_feature_cols)
    pred = np.asarray(model.predict(pool), dtype=float)
    return rearrange_quantiles(np.atleast_2d(pred).reshape(len(df), -1))


def quantile_col_name(target_col: str, level: float) -> str:
    """
    Canonical column name ``f"{target_col}_q{level:g}"`` (e.g. ``"target_t_plus_0_q0.95"``)
    used to store predicted quantiles in DataFrames across all quantile forecasters and DDLT.
    """
    return f"{target_col}_q{level:g}"


@dataclass
class CatBoostQuantileModel:
    """
    Serializable container holding the fitted global multi-horizon ``CatBoostRegressor``
    (one model per partition group under key ``GLOBAL_MODEL_KEY = "__global__"``) and its
    :class:`HorizonStackSpec` metadata.
    """

    quantiles: tuple[float, ...]
    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple, dict[str, Any]] = field(default_factory=dict)
    horizon_feature_cols: dict[str, list[str]] = field(default_factory=dict)
    horizon_cat_feature_cols: dict[str, list[str]] = field(default_factory=dict)
    stack_spec: HorizonStackSpec | None = None

    @property
    def is_global_multi_horizon(self) -> bool:
        """Return True when using the single-model stacked multi-horizon architecture."""
        return self.stack_spec is not None

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        """Normalize a scalar or tuple of group values into a canonical tuple of strings."""
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def features_for_target(self, target_col: str) -> tuple[list[str], list[str]]:
        """Return ``(numerical_cols, categorical_cols)`` used by ``target_col`` (or stacked model)."""
        if self.stack_spec is not None:
            return self.stack_spec.stacked_num_cols, self.stack_spec.stacked_cat_cols
        num_cols = self.horizon_feature_cols.get(target_col, self.feature_cols)
        cat_cols = self.horizon_cat_feature_cols.get(target_col, self.cat_feature_cols)
        return num_cols, cat_cols

    def quantile_cols(self, target_col: str) -> list[str]:
        """Return the ordered list of quantile column names for ``target_col``."""
        return [quantile_col_name(target_col, q) for q in self.quantiles]

    def feature_importance(self) -> pd.DataFrame:
        """Return a tidy DataFrame of CatBoost feature importances across all groups."""
        rows = []
        for group_key, group_models in self.models.items():
            for target, model in group_models.items():
                label = "all_horizons" if target == GLOBAL_MODEL_KEY else target
                for feat, imp in zip(model.feature_names_, model.get_feature_importance()):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, group_key)),
                            "target": label,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "catboost") -> None:
        """Save all ``CatBoostRegressor`` models as ``.cbm`` files plus ``<prefix>_meta.json`` in ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "architecture": "global_multi_horizon" if self.stack_spec is not None else "per_horizon",
            "quantiles": list(self.quantiles),
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "train_groups": self.train_groups,
            "horizon_feature_cols": self.horizon_feature_cols,
            "horizon_cat_feature_cols": self.horizon_cat_feature_cols,
            "stack_spec": self.stack_spec.to_dict() if self.stack_spec is not None else None,
            "models": [],
        }
        for group_key, group_models in self.models.items():
            group_str = "_".join(str(k) for k in group_key) or "all"
            for target, model in group_models.items():
                suffix = "global" if target == GLOBAL_MODEL_KEY else target
                if isinstance(model, GPUQuantileEnsemble):
                    file_names: list[str] = []
                    for q, q_model in zip(model.quantiles, model.models):
                        q_file = f"{prefix}_{group_str}_{suffix}_q{q:g}.cbm"
                        q_model.save_model(str(out_dir / q_file))
                        file_names.append(q_file)
                    meta["models"].append(
                        {
                            "group_key": [str(k) for k in group_key],
                            "target": target,
                            "files": file_names,
                            "ensemble_quantiles": [float(q) for q in model.quantiles],
                            "best_iteration": model.get_best_iteration(),
                        }
                    )
                else:
                    file_name = f"{prefix}_{group_str}_{suffix}.cbm"
                    model.save_model(str(out_dir / file_name))
                    meta["models"].append(
                        {
                            "group_key": [str(k) for k in group_key],
                            "target": target,
                            "file": file_name,
                            "best_iteration": model.get_best_iteration(),
                        }
                    )
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "catboost") -> "CatBoostQuantileModel":
        """Reconstruct a :class:`CatBoostQuantileModel` from ``<prefix>_meta.json`` and ``.cbm`` files in ``out_dir``."""
        from catboost import CatBoostRegressor

        out_dir = Path(out_dir)
        with open(out_dir / f"{prefix}_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        stack_spec_raw = meta.get("stack_spec")
        stack_spec = HorizonStackSpec.from_dict(stack_spec_raw) if stack_spec_raw is not None else None
        obj = cls(
            tuple(meta["quantiles"]),
            meta["target_cols"],
            meta["feature_cols"],
            meta["cat_feature_cols"],
            meta["train_groups"],
            horizon_feature_cols=meta.get("horizon_feature_cols", {}),
            horizon_cat_feature_cols=meta.get("horizon_cat_feature_cols", {}),
            stack_spec=stack_spec,
        )
        for entry in meta["models"]:
            if "files" in entry:
                sub_models = []
                for q_file in entry["files"]:
                    q_m = CatBoostRegressor()
                    q_m.load_model(str(out_dir / q_file))
                    sub_models.append(q_m)
                q_levels = tuple(float(q) for q in entry.get("ensemble_quantiles", meta["quantiles"]))
                model: Any = GPUQuantileEnsemble(quantiles=q_levels, models=sub_models)
            else:
                model = CatBoostRegressor()
                model.load_model(str(out_dir / entry["file"]))
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = model
        return obj
