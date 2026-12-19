# Feature Engineering Guide

Complete reference for OptiStock's feature engineering pipeline: built-in `DiscreteTimeSeries` lags and covariates, calendar sources (Gregorian, Hindu lunisolar, events), `CalendarDimension` annual anchors, and pluggable feature blocks.

> [!NOTE]
> Pluggable feature blocks are **opt-in**. Core `DiscreteTimeSeries(...)`, `add_calendar_features`, and `add_feature` work on their own; call `ts.add_feature_block(block)` whenever you want richer calendar, annual-lag, festival-lift, hierarchy, or intraday features.

## Contents

1. [Architecture](#1-architecture)
2. [Built-in `DiscreteTimeSeries` features](#2-built-in-discretetimeseries-features)
3. [Calendar sources](#3-calendar-sources)
4. [Calendar dimension and annual anchors](#4-calendar-dimension-and-annual-anchors)
5. [Feature blocks](#5-feature-blocks)
6. [Handling events that differ between years](#6-handling-events-that-differ-between-years)
7. [Hindu calendar engine and external libraries](#7-hindu-calendar-engine-and-external-libraries)
8. [Leakage, horizon alignment, and persistence](#8-leakage-horizon-alignment-and-persistence)
9. [Feature catalogue](#9-feature-catalogue)
10. [Recommended ablation plan](#10-recommended-ablation-plan)

---

## 1. Architecture

```mermaid
flowchart TD
    G["GregorianCalendar"] --> D
    H["HinduCalendar"] --> D
    E["EventCalendar (explicit + derived Hindu festivals)"] --> D
    D["CalendarDimension: date table + annual anchors + event context"]
    D --> HD["Historical demand: DemandStatsBlock, HierarchyBlock, AnnualLagBlock"]
    D --> EM["Event-aware matching: AnnualLagBlock (festival/normal), EventLiftBlock"]
    D --> CF["CalendarFeatureBlock"]
    I["IntradayFeatureBlock (sub-daily panels)"] --> P
    HD --> P["DiscreteTimeSeries panel: series x period features"]
    EM --> P
    CF --> P
    P --> M["GLM · CatBoost · XGBoost · Count GBT · Router"]
```

Three layers of abstraction keep date math decoupled from panel operations:

| Layer | Base class | Responsibility | Built-in implementations |
|---|---|---|---|
| **Calendar source** | [`CalendarSource`](../../src/opti_stock/features/calendars/base.py) | Pure function `dates -> date-level DataFrame`; JSON-serializable config | `GregorianCalendar`, `HinduCalendar`, `EventCalendar` |
| **Calendar dimension** | [`CalendarDimension`](../../src/opti_stock/features/calendar_dimension.py) | Merges sources into one date table; precomputes **annual anchors** and historical event context once per date | — |
| **Feature block** | [`FeatureBlock`](../../src/opti_stock/features/blocks.py) | Computes vectorized features on a dense `PanelGrid` (daily) or `PeriodGrid` (native granularity) and attaches them to `ts.df` | `CalendarFeatureBlock`, `DemandStatsBlock`, `AnnualLagBlock`, `EventLiftBlock`, `HierarchyBlock`, `IntradayFeatureBlock` |

Custom calendars (`@register_source`) and custom feature blocks (`@register_block`) serialize automatically into `TimeSeriesFeatureSpec` and replay identically on `load_forecaster(...).predict_from_raw(...)`.

---

## 2. Built-in `DiscreteTimeSeries` features

Constructing [`DiscreteTimeSeries`](../../src/opti_stock/time_series.py) automatically generates leak-free autoregressive features (all computed strictly from past periods `<= t - 1` and `log1p`-scaled):

| Constructor parameter | Default | Generated columns |
|---|---|---|
| `lags` | `(1, 7, 14)` | `lag_<k>` |
| `rolling_windows` | `(7, 28)` | `rolling_mean_<w>` (1-step shifted) |
| `include_std_dev` | `False` | `rolling_std_<w>` |
| `include_zero_freq` | `False` | `zero_freq_<w>`, `log_periods_since_last_sale` |
| `include_trend_features` | `False` | `trend_<short>_vs_<long>` |
| `use_best_fit_feature` | `False` | Per-series historical best-fit distribution (`nbinom`, `binom`, `poisson`, `geom`, `uniform`, `hurdle_poisson`, `hurdle_nbinom`) as features |
| `use_one_hot_encoding` | `True` | One-hot encodes categoricals (for GLMs) vs. keeps native categoricals (for CatBoost / XGBoost) |
| `stockout_col` / `in_stock_col` / `available_stock_col` | `None` | Optional right-censoring indicator or available inventory column for Out-of-Stock (OOS) de-censoring |
| `decensor_oos` | `"auto"` | `"auto"` enables Numba-accelerated `best_fit` EM + conditional tail expectation `E[D \| D >= c]` iff a censoring column is passed (`False` disables) |

### Optional Out-of-Stock (OOS) De-censoring

When historical sales are right-censored by stockouts, pass any one of `stockout_col` (`1`/`True` = stockout), `in_stock_col` (`0`/`False` = stockout), or `available_stock_col` (`sales >= available_stock` = right-censored) to `DiscreteTimeSeries`:

1. **Right-censored Expected-Histogram EM** (`decensor_em_iters=5`) fits the best parametric family across all 7 families (`nbinom`, `binom`, `poisson`, `geom`, `uniform`, `hurdle_poisson`, `hurdle_nbinom`) strictly on training rows (`is_test == 0`) in parallel via Numba.
2. **Conditional tail expectation** replaces censored observations $c_{i,t}$ with $\tilde{D}_{i,t} = \mathbb{E}[D \mid D \ge c_{i,t}]$ for all autoregressive features, feature blocks, SBC regime classification, and (when `decensor_targets=True`) training targets — while leaving test-window `target_t_plus_h` actuals and `ts.raw_df[var_col]` untouched for leak-free evaluation.
3. Persists automatically in `TimeSeriesFeatureSpec` so `load_forecaster(...).predict_from_raw(...)` replays causal lag de-censoring at inference time.

### `add_calendar_features(...)`

Attaches weekday or weekend indicators from a calendar DataFrame:

- `day_of_week_col`: column name (e.g. `"wday"`).
- `use_day_of_week_features=True` / `use_week_end_feature=False` (mutually exclusive).
- `weekend_values`: defaults to `{1, 2}` (M5 Sat/Sun) when `day_of_week_col` is provided, or `{5, 6}` when inferred from a datetime `period_col`.
- `future_horizons=(1, 2, ...)`: attaches future calendar values for target days `t + h` via negative lags.

### `add_feature(...)`

Joins any external table (prices, promotions, weather, SNAP flags) onto the panel:

- `join_on`: extra join keys beyond `period_col` (e.g. `["store_id", "item_id"]` for prices, `[]` for global calendar columns).
- `lags`: positive integers for past values, **negative integers** (`-1, -2, ...`) for future-known covariates (works beyond `end_period` in production mode).
- `rolling_windows`: trailing rolling means on the external covariate.
- `is_cat_feature`: marks the column as categorical (one-hot or native depending on `use_one_hot_encoding`).

---

## 3. Calendar sources

### 3.1 `GregorianCalendar`

Source: [`features/calendars/gregorian.py`](../../src/opti_stock/features/calendars/gregorian.py)

| Column | Description |
|---|---|
| `day_of_week` (categorical), `is_weekend` | Weekly seasonality (Monday = 0; `weekend_days` configurable, e.g. `(6,)` for Sunday-only) |
| `day_of_month`, `month`, `quarter`, `week_of_year`, `day_of_year` | Civil date parts |
| `doy_sin_k`, `doy_cos_k` (`k = 1..fourier_order`) | Smooth annual Fourier harmonics — preferable to month dummies in GLMs |
| `days_since_month_start`, `days_to_month_end`, `is_month_start`, `is_month_end` | Start/end-of-month effects |
| `days_to_payday`, `days_since_payday`, `is_payday` | Salary cycle (`paydays=(1, -1)` = 1st and last day of month) |
| `is_public_holiday` | From explicit `holidays=[...]` and/or `holiday_country="IN"` (requires optional `holidays` package) |

### 3.2 `HinduCalendar`

Source: [`features/calendars/hindu.py`](../../src/opti_stock/features/calendars/hindu.py)

| Column | Description |
|---|---|
| `tithi` | Lunar day 1–30 prevailing at local sunrise (1–15 Shukla, 16–30 Krishna) |
| `paksha_day`, `is_shukla_paksha` | Position within the fortnight |
| `masa`, `masa_name` (categorical), `masa_amanta` | Lunar month (`1 = Chaitra … 12 = Phalguna`); `month_scheme="amanta"` or `"purnimanta"` |
| `is_adhika_masa` | Intercalary month flag (e.g. adhika Shravana 2023, adhika Jyeshtha 2026) |
| `hindu_year` | Lunisolar year (Vikram Samvat = `hindu_year + 57`) |
| `lunar_phase_sin`, `lunar_phase_cos` | Continuous lunar phase |
| `is_purnima`, `is_amavasya`, `is_ekadashi` | Full moon, new moon, fasting day |
| `is_shravan`, `is_navratri` | Period-specific consumption flags |
| `solar_rashi` | Sidereal solar month (`0 = Mesha`) |

`HinduCalendar.festival_events(start, end)` derives ~20 major festivals from `DEFAULT_FESTIVAL_RULES` (Makar Sankranti, Baisakhi, Ugadi/Gudi Padwa, Chaitra & Sharad Navratri, Ram Navami, Akshaya Tritiya, Raksha Bandhan, Krishna Janmashtami, Ganesh Chaturthi, Dussehra, Karva Chauth, Dhanteras, Diwali, Govardhan Puja, Bhai Dooj, Chhath Puja, Maha Shivaratri, Holika Dahan, Holi). Add custom festivals with `FestivalRule("hartalika_teej", masa=6, tithi=3, observance="sunrise")`.

### 3.3 `EventCalendar`

Source: [`features/calendars/events.py`](../../src/opti_stock/features/calendars/events.py)

Replaces a single `is_event` flag with response-curve features:

- `is_event_day`, `event_name` (categorical), `event_type` (categorical), `event_count`, `event_duration`, `event_day_index`, `is_commercial_event`.
- `days_to_event`, `days_since_event`, `next_event_name`.
- `is_pre_event_window`, `is_post_event_window`, `event_phase` (`pre` / `event` / `post` / `none`), `is_event_affected`.
- Signed `days_to_<event>` for every event in `track_events=[...]` (captures event-specific lead-up curves).
- `event_frac_trailing_<w>`: fraction of event-affected days in trailing rolling windows.

Events can come from a DataFrame (`events=...`), a wide M5-style calendar (`EventCalendar.from_wide_calendar(m5_cal)`), derived Hindu festivals (`hindu_festivals=HinduCalendar(...)`), or any combination.

---

## 4. Calendar dimension and annual anchors

[`CalendarDimension.build(start, end)`](../../src/opti_stock/features/calendar_dimension.py) merges all sources into one date table and adds, for each anchor `a` in `anchors` and year offset `k` in `anchor_years`, the comparable past date and its historical context (prefix `<a>_y<k>_`):

| Anchor | Comparable date for target day `d` | Best suited for |
|---|---|---|
| `weekday` | `d − 364k` | Weekly-seasonal products and normal days |
| `gregorian` | Same civil date `k` years earlier | Fixed-date holidays (Christmas, Independence Day), month-end |
| `hindu` | Same `(masa, tithi)` `k` lunisolar years earlier | Lunar-driven consumption (Ekadashi, Shravan, Navratri) |
| `festival` | Same offset relative to the same festival `k` occurrences earlier (falls back to `weekday` outside festival windows) | Moving festivals and recurring sales events (Diwali, Holi, Prime Day) |

Context columns per anchor: `available`, `lag_days`, `date`, `is_event`, `is_event_affected`, `event_name`, `event_match`, `event_new`, `event_lost`, `event_transition`, `weekday_match`, `payday_match`, and `matched` (festival anchor only).

---

## 5. Feature blocks

All blocks live in [`features/blocks.py`](../../src/opti_stock/features/blocks.py):

| Block | Resolution & alignment | Main columns |
|---|---|---|
| `CalendarFeatureBlock(dim, columns=None)` | Daily → target `t+h` | Selected `CalendarDimension` columns (default: all source columns) |
| `DemandStatsBlock(windows, stats)` | Native period → origin `t` | `rolling_median_w`, `rolling_max_w`, `ewma_w`, `nonzero_mean_w`, `rolling_cv_w`, `zero_freq_ext_w`, `mean_ratio_s_l` |
| `AnnualLagBlock(dim, windows, stats, context)` | Daily → target `t+h` | `lag_<a>_y<k>`, `lag_<a>_y<k>_mean_w`, `lag_<a>_y<k>_normal_mean_w`, `lag_<a>_y<k>_zero_freq_w`, `lag_<a>_y<k>_event_frac_w`, `<a>_y<k>_<context>` |
| `EventLiftBlock(dim, alpha, shrinkage, hierarchy_col)` | Daily → target `t+h` | `hist_event_lift`, `hist_event_n`, `hist_event_mean`, `hist_event_zero_freq` |
| `HierarchyBlock(level_cols, windows)` | Native period → origin `t` | `<level>_rolling_mean_w`, `<level>_share_w`, `<level>_growth_s_l` |
| `IntradayFeatureBlock(fourier_order, same_slot_windows, ...)` | Sub-daily period → target `t+h` | `hour_of_day`, `minute_of_hour` (<1h), `slot_of_day`, `is_active_hour`, `tod_sin_k`/`tod_cos_k`, `tow_sin_k`/`tow_cos_k`, `slot_mean_<w>d`, `weekslot_mean_<m>w` |

> [!TIP]
> On non-daily panels (`freq="h"`, `"30min"`, `"W"`), `CalendarFeatureBlock`, `AnnualLagBlock`, and `EventLiftBlock` stay on a compact daily `PanelGrid` and map onto each target period `t + h`, while `DemandStatsBlock`, `HierarchyBlock`, and `IntradayFeatureBlock` run on the native `PeriodGrid`. See [Tutorial 11 — Time Granularity](../tutorials/11-time-granularity.md).

### Key block details

- **`calendar_df` mapping**: when `period_col` is an integer day index (e.g. M5), pass `calendar_df=calendar_df` (with `period_col` and `date`) on the **first** `add_feature_block` call. `PeriodDateMapper` records the linear mapping in the block config so inference never needs it again. If `period_col` is already datetime, omit `calendar_df`.
- **Annual history requirement**: `AnnualLagBlock` and `EventLiftBlock` need more than one year of history (`>= 400 * max(anchor_years)` days) both during training and in `predict_from_raw`. Rows whose anchor predates the history receive `0` and `<anchor>_y<k>_available = 0`.
- **EventLiftBlock shrinkage**: computes per-SKU, per-phase log-lifts $\log((\bar{y}_{\text{event}} + \alpha) / (\bar{y}_{\text{normal}} + \alpha))$ from **previous** occurrences only and shrinks sparse SKUs toward the `hierarchy_col` lift via $(n L_{\text{sku}} + \kappa L_{\text{cat}}) / (n + \kappa)$.
- **GLMs vs. GBDTs**: with `use_one_hot_encoding=True` (GLMs), prefer compact numeric indicators (`is_event_day`, `event_new`, `event_lost`, `hist_event_lift`) over high-cardinality `event_name` dummies. With CatBoost / XGBoost (`use_one_hot_encoding=False`), categorical columns are handled natively.

---

## 6. Handling events that differ between years

With moving festivals (Diwali, Holi, Easter, Ramadan), a naive `lag_364` fails in both directions:
- *Event now, not then*: Diwali 2024 (31 Oct) maps via `d − 364` to 2 Nov 2023 (an ordinary day) → `lag_364` **under-states** demand.
- *Event then, not now*: 10 Nov 2024 maps to 12 Nov 2023 (Diwali 2023) → `lag_364` **over-states** demand.

OptiStock addresses this at two levels:
1. **Mismatch context flags** — `is_event_day` (target day) + `<anchor>_y<k>_is_event` (anchor day), plus explicit interaction flags `event_new`, `event_lost`, `event_match`, and `event_transition` (`none` / `same` / `new` / `lost` / `changed`) for additive GLMs.
2. **Fixing the lag at the source**:
   - `festival` / `hindu` anchors compare Diwali with last year's Diwali (and *Diwali − 3* with *last Diwali − 3*).
   - `lag_<a>_y<k>_normal_mean_w` strips event-affected days from the annual window to form a clean "normal-day" baseline.
   - `EventLiftBlock` supplies a shrunk multiplicative event lift learned from previous occurrences.

---

## 7. Hindu calendar engine and external libraries

`HinduCalendar` ships with a dependency-free vectorized NumPy astronomical engine (truncated Meeus Sun/Moon longitudes, Lahiri ayanamsa, NOAA sunrise/sunset, Newton-iterated new moons and solar ingresses). Tithi boundaries are accurate to a few minutes and tested against published 2022–2025 Delhi festival dates and the 2023 adhika Shravana.

> [!WARNING]
> When a tithi boundary falls within minutes of sunrise/observance time, or where regional traditions differ (Smarta vs. Vaishnava, Bengali/Tamil solar calendars), dates can differ by one day from a local almanac. Validate key festivals for your region and pass authoritative overrides via `EventCalendar(events=...)`.

| External library | Engine | Best use |
|---|---|---|
| `drik-panchanga` | Swiss Ephemeris | High-precision astronomical validation and generating override tables |
| `panchang` | Rust + Swiss Ephemeris | Convenient precomputed festival lists (Python ≥ 3.11) |
| `jyotisha` | Custom astronomical engine | Comprehensive regional festival database for offline table generation |
| `holidays` | Curated tables | National/state `is_public_holiday` in `GregorianCalendar` (not a lunar Panchanga) |

---

## 8. Leakage, horizon alignment, and persistence

- **Strict leak-freedom**: origin blocks (`DemandStatsBlock`, `HierarchyBlock`) read demand `<= t - 1` only. `AnnualLagBlock` raises `ValueError` if any `(window, horizon)` combination could touch `>= t`. `EventLiftBlock` only aggregates occurrences that ended strictly before any origin forecasting the target.
- **Horizon alignment**: target-day features are stored as `<name>` ($h = 0$) and `<name>_lag_minus_<h>` ($h \ge 1$) and registered in `ts.target_horizon_map`. Per-horizon GLMs select the exact target-day column for each horizon; stacked global models (CatBoost, XGBoost) collapse each family into a single target-day column.
- **Persistence**: every block's config is stored in `TimeSeriesFeatureSpec.block_specs` and replayed automatically by `transform` / `predict_from_raw` / `load_forecaster`. Calendars recompute dynamically from config, extending seamlessly into future dates.

---

## 9. Feature catalogue

| Group | Status | Implemented in |
|---|---|---|
| Short-term dynamics (lags, rolling mean/std/median/max, EWMA, CV, zero freq, days since sale, non-zero mean, trend) | Implemented | `DiscreteTimeSeries` + `DemandStatsBlock` |
| Gregorian calendar (weekday, weekend, Fourier, month start/end, payday, public holiday) | Implemented | `GregorianCalendar` |
| Hindu lunisolar calendar (tithi, paksha, masa, adhika masa, lunar phase, Ekadashi, Navratri, Shravan) | Implemented | `HinduCalendar` |
| Event response curves (pre/post windows, days to/since, phase, tracked events, trailing event fraction) | Implemented | `EventCalendar` |
| Multi-calendar annual lags (`weekday`, `gregorian`, `hindu`, `festival`) + event mismatch context | Implemented | `CalendarDimension` + `AnnualLagBlock` |
| Event-adjusted baselines & shrunk historical lifts | Implemented | `AnnualLagBlock` (`normal_mean`) + `EventLiftBlock` |
| Hierarchical demand (category mean, growth, SKU share) | Implemented | `HierarchyBlock` |
| Intraday seasonality & same-slot profiles (sub-daily panels) | Implemented | `IntradayFeatureBlock` |
| Region-keyed event dimensions / `days_to_event` splines / calendar-similarity-weighted demand | Planned | Use per-region panels or custom `FeatureBlock` meanwhile |

---

## 10. Recommended ablation plan

Add blocks incrementally — especially for GLMs, where multicollinearity hurts more than in tree models:

1. **V0**: built-in demand lags, rolling means, price, and intermittency features.
2. **V1**: `CalendarFeatureBlock` (Gregorian) + `AnnualLagBlock(anchors=("weekday", "gregorian"))`.
3. **V2**: `HinduCalendar` columns + `AnnualLagBlock(anchors=("hindu",))` (on Indian / lunisolar retail data).
4. **V3**: `EventCalendar` columns (`days_to_<event>`, pre/post windows).
5. **V4**: anchor event context and mismatch flags (`is_event`, `event_new`, `event_lost`).
6. **V5**: event-adjusted baselines (`normal_mean`) + `EventLiftBlock`.
7. **V6**: `HierarchyBlock` + hierarchical shrinkage in `EventLiftBlock`.

Slice evaluation metrics by `event_phase` (`none` / `pre` / `event` / `post`) rather than relying only on aggregate WMAPE.
