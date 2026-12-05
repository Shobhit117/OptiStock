# Feature Engineering Guide — Calendars, Events, Annual Lags & Feature Blocks

This guide covers the `probabilistic_modeling.features` subpackage: how it is put together, which
features it can produce, and how to use it. It also explains how the library handles **events that
happen this year but not last year (or vice versa)**, and which Python libraries to use for **Hindu
festivals**.

> [!NOTE]
> Everything here is **opt-in**. Existing pipelines (`DiscreteTimeSeries(...)`,
> `add_calendar_features`, `add_feature`) behave exactly as before. You add new features by calling
> `ts.add_feature_block(block)`.

---

## Contents

1. [Architecture](#1-architecture)
2. [Quick start](#2-quick-start)
3. [Calendar sources](#3-calendar-sources)
4. [Calendar dimension & annual anchors](#4-calendar-dimension--annual-anchors)
5. [Feature blocks](#5-feature-blocks)
6. [Events that differ between years](#6-events-that-differ-between-years)
7. [Hindu calendar: built-in engine and external libraries](#7-hindu-calendar-built-in-engine-and-external-libraries)
8. [Leakage, alignment & persistence](#8-leakage-alignment--persistence)
9. [Feature catalogue: what is implemented](#9-feature-catalogue-what-is-implemented)
10. [Recommended ablation plan](#10-recommended-ablation-plan)

---

## 1. Architecture

```mermaid
flowchart TD
    G["GregorianCalendar"] --> D
    H["HinduCalendar"] --> D
    E["EventCalendar (explicit events + derived Hindu festivals)"] --> D
    D["CalendarDimension: date table + annual anchors + historical event context"]
    D --> HD["Historical demand: DemandStatsBlock, HierarchyBlock, AnnualLagBlock"]
    D --> EM["Event-aware matching: AnnualLagBlock (festival anchor, normal-day means), EventLiftBlock"]
    D --> CF["CalendarFeatureBlock"]
    HD --> P["DiscreteTimeSeries panel: SKU x location x date features"]
    EM --> P
    CF --> P
    P --> M1["Hurdle: occurrence P(Y > 0)"]
    P --> M2["Hurdle: magnitude P(Y = y | Y > 0)"]
```

There are three layers of abstraction:

| Layer | Base class | Responsibility | Implementations |
|---|---|---|---|
| Calendar source | `CalendarSource` | Pure function `dates -> date-level attributes`; JSON-serializable config | `GregorianCalendar`, `HinduCalendar`, `EventCalendar` |
| Calendar dimension | `CalendarDimension` | Combines sources into one table, adds **annual anchors** (comparable dates in previous years) and their **historical event context** | — |
| Feature block | `FeatureBlock` | Computes features on a dense `series × date` grid and attaches them to the panel (origin-aligned or target-day-aligned); serialized into the feature spec | `CalendarFeatureBlock`, `DemandStatsBlock`, `AnnualLagBlock`, `EventLiftBlock`, `HierarchyBlock` |

Adding a new calendar (e.g. an Islamic Hijri calendar for Eid/Ramadan) means writing one
`CalendarSource` subclass with a `build(dates)` method and decorating it with `@register_source`;
adding a new feature family means writing one `FeatureBlock` subclass with `compute(ts, grid)` and
`@register_block`. Both automatically work with save/load and `predict_from_raw`.

Source files:

| File | Content |
|---|---|
| [`features/calendars/base.py`](../src/probabilistic_modeling/features/calendars/base.py) | `CalendarSource` ABC, registry |
| [`features/calendars/gregorian.py`](../src/probabilistic_modeling/features/calendars/gregorian.py) | `GregorianCalendar` |
| [`features/calendars/hindu.py`](../src/probabilistic_modeling/features/calendars/hindu.py) | `HinduCalendar`, astronomical engine, `FestivalRule`, `DEFAULT_FESTIVAL_RULES` |
| [`features/calendars/events.py`](../src/probabilistic_modeling/features/calendars/events.py) | `EventCalendar` |
| [`features/calendar_dimension.py`](../src/probabilistic_modeling/features/calendar_dimension.py) | `CalendarDimension`, annual anchors |
| [`features/blocks.py`](../src/probabilistic_modeling/features/blocks.py) | `FeatureBlock` ABC, all blocks, `PeriodDateMapper`, `PanelGrid` |

---

## 2. Quick start

```python
from probabilistic_modeling import DiscreteTimeSeries, GLMForecaster
from probabilistic_modeling.features import (
    GregorianCalendar, HinduCalendar, EventCalendar, CalendarDimension,
    CalendarFeatureBlock, AnnualLagBlock, EventLiftBlock, DemandStatsBlock, HierarchyBlock,
)

# 1. Calendar sources
hindu = HinduCalendar(latitude=19.08, longitude=72.88, month_scheme="amanta")      # Mumbai
events = EventCalendar(
    events=promo_calendar_df,              # date, event_name, [event_type, duration_days, is_commercial]
    hindu_festivals=hindu,                 # + Diwali, Holi, Navratri, ... derived automatically
    pre_window=10, post_window=3,
    track_events=["diwali", "holi", "big_billion_days"],
)
dim = CalendarDimension(
    [GregorianCalendar(paydays=(1, -1), holiday_country="IN"), hindu, events],
    anchors=("weekday", "gregorian", "hindu", "festival"),
    anchor_years=(1, 2),
)

# 2. Panel + feature blocks
ts = DiscreteTimeSeries(sales_df, ["store_id", "cat_id", "item_id"], "day", "demand",
                        num_future_targets=14, num_test_days=28, include_zero_freq=True)
ts.add_feature_block(CalendarFeatureBlock(dim, columns=[
    "day_of_week", "doy_sin_1", "doy_cos_1", "days_to_payday",
    "tithi", "is_ekadashi", "is_navratri", "is_shravan",
    "event_name", "is_pre_event_window", "days_to_diwali",
]), calendar_df=calendar_df)                                      # calendar_df: day -> date mapping
ts.add_feature_block(AnnualLagBlock(dim, windows=(7, 28)))
ts.add_feature_block(EventLiftBlock(dim, hierarchy_col="cat_id"))
ts.add_feature_block(DemandStatsBlock(windows=(7, 28, 56)))
ts.add_feature_block(HierarchyBlock(level_cols=["cat_id"], windows=(7, 28)))

GLMForecaster(hurdle=True).fit(ts)
```

`calendar_df` is only needed the **first** time a block is applied and only when `period_col` holds
integers: it must contain `period_col` and `date`, and defines the linear mapping
`date = origin_date + (period - origin_period)`. If `period_col` already holds dates, omit it.
The mapping is stored in the block config, so inference never needs it.

> [!IMPORTANT]
> Annual features need **more than one year of history** in the sales table you pass, both at training
> time and in `predict_from_raw` (pass at least `400 * max(anchor_years)` days). Rows whose anchor falls
> before the start of history get `0` and `<anchor>_y<k>_available = 0`.

---

## 3. Calendar sources

### 3.1 `GregorianCalendar`

| Column | Description |
|---|---|
| `day_of_week` (categorical), `is_weekend` | weekly seasonality (Monday = 0; `weekend_days` configurable, e.g. `(6,)` for Sunday-only) |
| `day_of_month`, `month`, `quarter`, `week_of_year`, `day_of_year` | civil date parts |
| `doy_sin_k`, `doy_cos_k` (`k = 1..fourier_order`) | smooth annual Fourier harmonics — preferable to month dummies in GLMs |
| `days_since_month_start`, `days_to_month_end`, `is_month_start`, `is_month_end` | beginning / end of month effects |
| `days_to_payday`, `days_since_payday`, `is_payday` | salary cycle; `paydays=(1, -1)` = 1st and last day of month |
| `is_public_holiday` | from `holidays=[...]` and/or `holiday_country="IN"` (needs `pip install holidays`) |

### 3.2 `HinduCalendar`

| Column | Description |
|---|---|
| `tithi` | lunar day 1–30 prevailing at local sunrise (1–15 Shukla, 16–30 Krishna) |
| `paksha_day`, `is_shukla_paksha` | position within the fortnight |
| `masa`, `masa_name` (categorical), `masa_amanta` | lunar month (1 = Chaitra … 12 = Phalguna); `month_scheme="amanta"` or `"purnimanta"` |
| `is_adhika_masa` | intercalary month (e.g. adhika Shravana 2023, adhika Jyeshtha 2026) |
| `hindu_year` | lunisolar year (Vikram Samvat = `hindu_year + 57`) |
| `lunar_phase_sin`, `lunar_phase_cos` | continuous lunar cycle |
| `is_purnima`, `is_amavasya`, `is_ekadashi` | full moon, new moon, fasting day |
| `is_shravan`, `is_navratri` | month-specific / period-specific consumption |
| `solar_rashi` | sidereal solar month (0 = Mesha) |

`HinduCalendar.festival_events(start, end)` returns festival dates (`DEFAULT_FESTIVAL_RULES`):
Makar Sankranti, Baisakhi, Ugadi/Gudi Padwa, Chaitra & Sharad Navratri (9-day periods), Ram Navami,
Akshaya Tritiya, Raksha Bandhan, Krishna Janmashtami, Ganesh Chaturthi, Dussehra, Karva Chauth,
Dhanteras, Diwali, Govardhan Puja, Bhai Dooj, Chhath Puja, Maha Shivaratri, Holika Dahan and Holi.
Custom festivals are one line: `FestivalRule("hartalika_teej", masa=6, tithi=3, observance="sunrise")`.

### 3.3 `EventCalendar`

Replaces a single `is_event` flag by rich context (see the module docstring for the full table):
`is_event_day`, `event_name`/`event_type` (categorical), `event_count`, `event_duration`,
`event_day_index`, `days_to_event`, `days_since_event`, `next_event_name`, `is_pre_event_window`,
`is_post_event_window`, `event_phase` (`pre` / `event` / `post` / `none`), `is_event_affected`,
`is_commercial_event`, signed `days_to_<event>` for tracked events (event-specific response curves;
e.g. dry fruits rise 10 days before Diwali, flowers on the day itself), and
`event_frac_trailing_<w>` (how contaminated the trailing rolling windows are).

Events can be supplied as a table, built from a wide calendar (`EventCalendar.from_wide_calendar(m5_calendar)`),
derived from the Hindu calendar (`hindu_festivals=HinduCalendar(...)`), or all three combined.

---

## 4. Calendar dimension & annual anchors

`CalendarDimension.build(start, end)` returns one row per date with every source column plus, for every
anchor `a` and year offset `k`, the **comparable past date** and its context (prefix `<a>_y<k>_`):

| Anchor | Comparable date for target day `d` | When it is the right comparison |
|---|---|---|
| `weekday` | `d − 364k` | weekly-seasonal products, "normal" days |
| `gregorian` | same civil date `k` years earlier | fixed-date holidays (Independence Day, Christmas), month-end effects |
| `hindu` | same (masa, tithi) `k` lunisolar years earlier | lunar-driven consumption (Ekadashi fasting, Shravan, Navratri) |
| `festival` | same offset relative to the same festival `k` occurrences earlier, if `d` is inside a festival's pre/event/post window; else falls back to `weekday` | festival-driven demand (Diwali, Holi, sales events) |

Context columns per anchor: `available`, `lag_days`, `date`, `is_event`, `is_event_affected`,
`event_name`, `event_match`, `event_new`, `event_lost`, `event_transition`, `weekday_match`,
`payday_match`, and `matched` (festival anchor only).

Example — Diwali 2024 (31 Oct):

| Anchor | Anchor date | Anchor was an event? | Transition |
|---|---|---|---|
| `weekday_y1` | 2023-11-02 | no (Diwali 2023 was 12 Nov) | `new` |
| `hindu_y1` | 2023-11-12 | yes, Diwali | `same` |
| `festival_y1` | 2023-11-12 | yes, Diwali | `same` |

---

## 5. Feature blocks

| Block | Alignment | Main columns |
|---|---|---|
| `CalendarFeatureBlock(dim, columns=None)` | target day `t+h` | any dimension column (default: all source columns) |
| `DemandStatsBlock(windows, stats)` | origin `t` | `rolling_median_w`, `rolling_max_w`, `ewma_w`, `nonzero_mean_w`, `rolling_cv_w`, `zero_freq_ext_w`, `mean_ratio_s_l` |
| `AnnualLagBlock(dim, windows, stats, context)` | target day | `lag_<a>_y<k>`, `lag_<a>_y<k>_mean_w`, `lag_<a>_y<k>_normal_mean_w`, `lag_<a>_y<k>_zero_freq_w`, `lag_<a>_y<k>_event_frac_w`, `<a>_y<k>_<context>` |
| `EventLiftBlock(dim, alpha, shrinkage, hierarchy_col)` | target day | `hist_event_lift`, `hist_event_n`, `hist_event_mean`, `hist_event_zero_freq` |
| `HierarchyBlock(level_cols, windows)` | origin | `<level>_rolling_mean_w`, `<level>_share_w`, `<level>_growth_s_l` |
| `IntradayFeatureBlock(fourier_order, same_slot_windows, ...)` | target period `t+h` | `hour_of_day`, `minute_of_hour` (<1h), `tod_sin_k`/`tod_cos_k`, `tow_sin_k`/`tow_cos_k`, `is_active_hour`, `slot_mean_<w>d`, `weekslot_mean_<m>w` (requires sub-daily `freq`, e.g. `freq="h"` or `"30min"`) |

> [!TIP]
> **Sub-daily & multi-day panels (`DiscreteTimeSeries(..., freq="h" | "30min" | "W")`).**
> `CalendarFeatureBlock`, `AnnualLagBlock` and `EventLiftBlock` always compute on a compact **daily** calendar grid (`PanelGrid`) and map onto each target period `t + h` (exact midnight-aware date lookup for sub-daily panels; span aggregation for weekly/monthly panels), while `DemandStatsBlock`, `HierarchyBlock` and `IntradayFeatureBlock` operate on the native **period** grid (`PeriodGrid`).

Notes:

- The existing constructor features (`lag_k`, `rolling_mean_w`, `rolling_std_w`, `zero_freq_w`,
  `log_days_since_last_sale`, `trend_s_vs_l`) remain in `DiscreteTimeSeries`; `DemandStatsBlock` adds the rest
  of the "short-term dynamics" group.
- `lag_weekday_y1` is `lag_364` aligned to each target day; `lag_festival_y2` is "corresponding festival two years ago".
- `normal_mean` excludes every event-affected day (pre / event / post windows) from the window — the
  *event-adjusted* baseline (`annual_normal_day_mean`).
- `EventLiftBlock` computes, for every past occurrence of each event and each phase (pre / event / post), the per-SKU
  log-lift `log((ȳ_event + α) / (ȳ_normal + α))` against a normal-day baseline before the event, averages the
  lifts of **previous** occurrences only, and shrinks them towards the hierarchy-level lift
  (`(n·L_sku + κ·L_category) / (n + κ)`), so sparse SKUs borrow strength from their category.
- Categorical columns are native categoricals for CatBoost (`use_one_hot_encoding=False`) and
  drop-first dummies for GLMs (`use_one_hot_encoding=True`). For GLMs prefer the compact numeric flags
  (`is_event_day`, `<a>_y<k>_is_event`, `event_new`, `event_lost`) over high-cardinality `event_name` dummies.

---

## 6. Events that differ between years

**The problem.** A lag feature such as `lag_364` silently assumes that the past date had the same
demand drivers as the target date. With moving festivals this fails both ways:

- *Event now, not then*: Diwali 2024 is 31 Oct; 364 days earlier (2 Nov 2023) was an ordinary day →
  `lag_364` **under-states** demand.
- *Event then, not now*: 10 Nov 2024 maps to 12 Nov 2023 = Diwali → `lag_364` **over-states** demand.

**Your proposal (two flags) is implemented** and is the foundation:

| Flag | Column |
|---|---|
| Flag 1: target date is an event day this year | `is_event_day` (from `CalendarFeatureBlock`) |
| Flag 2: the lag date was an event day | `<anchor>_y<k>_is_event` (from `AnnualLagBlock` context) |

With a tree model (CatBoost) the two flags are enough for the model to learn the four cases. A GLM is
additive on the log scale, so it cannot form the interaction by itself; the library therefore also
provides the explicit mismatch indicators `event_new` (flag 1 and not flag 2), `event_lost`
(flag 2 and not flag 1) and `event_match` (same event both years), plus a categorical
`event_transition` (`none` / `same` / `new` / `lost` / `changed`).

**Going further than flags — fix the lag instead of only flagging it.** Flags tell the model that a lag
is contaminated, but the model still has to learn by how much from relatively few festival days. Three
complementary mechanisms reduce the problem at the source:

1. **Festival-aligned anchors** (`festival` anchor): inside a festival window, compare Diwali with last
   year's Diwali (and *Diwali − 3 days* with *last Diwali − 3 days*), not with the same weekday. The
   `hindu` anchor does the same for every lunar date.
2. **Event-excluded baselines** (`lag_<a>_y<k>_normal_mean_w`): the window around last year's date with
   event-affected days removed — an uncontaminated "what does a normal day look like" level. Together with
   `lag_<a>_y<k>_event_frac_w` the model knows how much was removed.
3. **Historical event lifts** (`EventLiftBlock`): a SKU-specific, shrunk multiplicative event effect
   estimated from previous occurrences. A good GLM specification is then roughly
   `log μ = β₀ + β₁·log1p(normal_mean) + β₂·is_event_day·hist_event_lift + β₃·event_lost + …`.

Short lags have the same issue (the `rolling_mean_28` before Diwali contains Dhanteras):
`event_frac_trailing_<w>` (from `EventCalendar`) measures how much of the trailing window was event days.

> [!TIP]
> Evaluate separately on normal days, pre-event windows, event days and post-event windows
> (`event_phase` is available as a column for slicing). Aggregate WMAPE / CRPS hide improvements on the
> small subset of days where these features matter.

---

## 7. Hindu calendar: built-in engine and external libraries

### 7.1 Built-in engine (no extra dependencies)

`HinduCalendar` contains a vectorized NumPy implementation of the needed astronomy: truncated Meeus
series for the Sun (~0.01°) and Moon (~0.02–0.05°) longitudes, a linear Lahiri ayanamsa, NOAA
sunrise/sunset, Newton-iterated new moons and solar ingresses. Tithi boundaries are accurate to a few
minutes. Festival dates follow observance rules (tithi prevailing at sunrise / midday / afternoon /
pradosh / midnight, Bhadra-aware Holika Dahan, Raksha Bandhan's 6-ghati rule, after-sunset sankranti
shift). The test suite checks Diwali, Holi, Raksha Bandhan, Sharad Navratri, Dussehra, Ganesh Chaturthi,
Maha Shivaratri and Makar Sankranti for 2022–2025 against published (Delhi) dates, and the 2023 adhika
Shravana. Building ~5 years of daily Panchanga takes well under a second.

> [!WARNING]
> Days where a tithi boundary falls within minutes of sunrise (or of the observance time) can differ by one
> day from a given almanac, and regional traditions differ (e.g. Smarta vs. Vaishnava Janmashtami/Ekadashi,
> Bengali solar calendar, Tamil/Kerala festivals such as Pongal/Onam that need nakshatra rules). For
> production, validate the festivals that matter for your categories against an official almanac for your
> region, and pass overrides via `EventCalendar(events=...)`.

### 7.2 Which external Python library is best for Hindu festivals?

| Library | Engine | Festival support | Verdict |
|---|---|---|---|
| **`drik-panchanga`** (`pip install drik-panchanga`) | Swiss Ephemeris (`pyswisseph`), Drik-ganita | Panchanga elements with exact end times, amanta & purnimanta; festivals must be derived by rules | **Best choice for an accurate astronomical source of truth** (validation, generating overrides). |
| **`panchang`** (`pip install panchang`, Python ≥ 3.11) | Rust core + Swiss Ephemeris | Daily Panchanga, muhurta windows and ~55 computed festivals (incl. Ekadashi variants) | **Most convenient if you just want festival dates**; newer project — validate before relying on it. |
| `jyotisha` (sanskrit-coders) | own astronomical engine | Very comprehensive festival database incl. regional festivals, ICS export | Most complete festival rules, but heavier and less stable API; good for generating festival tables offline. |
| `holidays` (`holidays.India()`) | curated tables | Gazetted national/state holidays only; lunar festivals hard-coded per year | Use for `is_public_holiday`, **not** as a Hindu calendar. |
| `pyjhora` | Swiss Ephemeris | Astrology-oriented (charts, dashas) | Overkill for retail features. |

**Recommendation.** Keep the built-in `HinduCalendar` as the default (zero dependencies, reproducible
inside saved models, fast). For your Indian retail data, generate the festival table for your regions
once with `drik-panchanga` (or `jyotisha`/`panchang`), diff it against `HinduCalendar.festival_events`,
and pass the authoritative dates to `EventCalendar(events=...)`. Because `CalendarSource` is pluggable,
a `SwissEphemerisHinduCalendar` adapter can be added later without touching the blocks.

> [!NOTE]
> Library capabilities above are based on their public documentation at the time of writing; none of
> them is installed or required by this project.

---

## 8. Leakage, alignment & persistence

- **Origin features** (`DemandStatsBlock`, `HierarchyBlock`) use demand up to `t − 1` only.
- **Target-day features** for `t + h` use calendar information (known in advance) or demand at least
  ~300 days in the past. `AnnualLagBlock` raises `ValueError` if a window/horizon combination could reach
  past `t − 1`; `EventLiftBlock` only uses occurrences that ended before any origin forecasting the target.
  A unit test perturbs all demand on/after an origin and asserts no feature at that origin changes.
- **Alignment.** Target-day features are stored as `<name>` (h = 0) and `<name>_lag_minus_<h>` and
  registered in `target_horizon_map`, so per-horizon GLMs use exactly the target-day value and the global
  CatBoost model collapses each family into one stacked column.
- **Persistence.** Each block's config (including calendar sources, explicit events and the period→date
  mapping) is stored in `TimeSeriesFeatureSpec.block_specs` and replayed by `transform` /
  `predict_from_raw` / `load_forecaster`. Calendars are recomputed from their configuration, so they extend
  automatically into the future.

---

## 9. Feature catalogue: what is implemented

Status of the feature groups from the feature-engineering design document.

| # | Group | Status | Where |
|---|---|---|---|
| 1 | Short-term demand dynamics (lags, rolling mean/std/median/max, EWMA, mean ratio, zero freq, days since sale, non-zero mean) | ✅ | constructor + `DemandStatsBlock` |
| 2 | Gregorian calendar (weekday, weekend, day-of-month, month, Fourier, month start/end, payday, public holiday) | ✅ | `GregorianCalendar` |
| 3 | Hindu calendar (masa, paksha, tithi, lunar phase, purnima, amavasya, ekadashi, adhika, shravan, navratri) | ✅ | `HinduCalendar` |
| 4 | Current event features (type, day, days to/since, pre/post windows, duration, day index, count, commercial) | ✅ | `EventCalendar` |
| 4 | `is_regional_event` | ⏳ partial | run one `EventCalendar` per region/panel (M5-style per-store pipelines); region-keyed dimensions not yet implemented |
| 4 | Spline basis of `days_to_event` for GLMs | ⏳ | `days_to_<event>` is available; spline expansion not yet built in |
| 5 | Multi-calendar annual lags (364, Gregorian, Hindu, festival, 2-year, window means) | ✅ | `AnnualLagBlock` |
| 6 | Historical event context (lag is event, event type, match, weekday match, payday match, window event fraction) | ✅ | `CalendarDimension` + `AnnualLagBlock` |
| 6 | `lag_was_promoted`, `lag_price_ratio`, `lag_was_stockout` | ⏳ | need promotion / price / stock tables; use `add_feature(..., lags=(364,))` meanwhile |
| 6 | `lag_days_to_event` | ⏳ | not yet exposed (the anchor's `days_to_event` can be added to the context list later) |
| 7 | Event-adjusted history (normal-day means, event mean, event zero freq, event lift with shrinkage) | ✅ | `AnnualLagBlock` (`normal_mean`), `EventLiftBlock` |
| 7 | `annual_normal_weekday_mean`, `historical_event_nonzero_mean` | ⏳ | — |
| 7 | Calendar-similarity-weighted demand (`calendar_matched_demand`, distance, count) | ⏳ | next step; the dimension already provides the match attributes needed for a similarity kernel |
| 8 | Price / promotion / availability | ⏳ partial | `sell_price`, relative price via `add_feature`; discount, promo recency, stock-out features need data tables |
| 9 | Hierarchical demand (category mean, growth, SKU share) | ✅ | `HierarchyBlock` |
| 9 | Category / brand / city event lifts, `sku_category_share_event`, `sku_age_days` | ⏳ partial | category-level lift used as shrinkage target inside `EventLiftBlock` |

---

## 10. Recommended ablation plan

Do not add everything at once — especially with GLMs, multicollinearity and over-parameterisation
become problems. Suggested sequence (each step = one or two `add_feature_block` calls):

| Experiment | Adds |
|---|---|
| V0 | existing demand, price and intermittency features |
| V1 | `CalendarFeatureBlock` (Gregorian) + `AnnualLagBlock(anchors=("weekday", "gregorian"))` |
| V2 | `HinduCalendar` columns + `AnnualLagBlock(anchors=("hindu",))` |
| V3 | `EventCalendar` columns (`days_to_<event>`, pre/post windows) |
| V4 | anchor event context and mismatch flags (`is_event`, `event_new`, `event_lost`) |
| V5 | event-adjusted history (`normal_mean`, `EventLiftBlock`) |
| V6 | calendar-similarity-weighted demand (not yet implemented) |
| V7 | hierarchical festival sensitivity (`EventLiftBlock(hierarchy_col=...)`, `HierarchyBlock`) |

Evaluate per `event_phase` slice (normal / pre / event / post) and on SKUs with high historical lift, not only in aggregate.
M5 is not a suitable dataset for validating the Hindu-calendar features; use several years of Indian
retail data with regional coverage.
