"""Human-readable display names, canonical ordering, and citations for OptiStock reports."""
from __future__ import annotations

REFERENCES: dict[str, str | tuple[str, str]] = {
    "czado2009": (
        "Czado, C., Gneiting, T., & Held, L. (2009). Predictive model assessment for count data. "
        "Biometrics, 65(4), 1254-1261."
    ),
    "gneiting2007": (
        "Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. "
        "Journal of the American Statistical Association, 102(477), 359-378."
    ),
    "syntetos2005": (
        "Syntetos, A. A., & Boylan, J. E. (2005). The accuracy of intermittent demand estimates. "
        "International Journal of Forecasting, 21(2), 303-314."
    ),
    "silver2017": (
        "Silver, E. A., Pyke, D. F., & Thomas, D. J. (2017). Inventory and Production Management in "
        "Supply Chains (4th ed.). CRC Press."
    ),
    "king2011": (
        "King, P. L. (2011). Crack the code: Understanding safety stock and mastering its equations. "
        "APICS Magazine, 21(4), 33-36."
    ),
    "huh2009": (
        "Huh, W. T., Janakiraman, G., Muckstadt, J. A., & Rusmevichientong, P. (2009). Asymptotic "
        "optimality of order-up-to policies in lost sales inventory systems. Operations Research, 57(4), 893-906."
    ),
}

MODEL_LABELS: dict[str, str] = {
    "glm": "GLM (Poisson / NB2)",
    "glm_hurdle": "Zero-Hurdle GLM",
    "catboost": "CatBoost Multi-Quantile",
    "legacy_catboost": "CatBoost Per-Horizon (Legacy)",
    "catboost_poisson": "CatBoost Poisson",
    "catboost_nbinom": "CatBoost NB2",
    "catboost_hurdle": "CatBoost Hurdle NB2",
    "catboost_hurdle_poisson": "CatBoost Hurdle Poisson",
    "xgboost": "XGBoost Multi-Quantile",
    "xgboost_mean": "XGBoost Point Mean",
    "xgboost_poisson": "XGBoost Poisson",
    "xgboost_nbinom": "XGBoost NB2",
    "xgboost_tweedie_nbinom": "XGBoost Tweedie-NB2",
    "xgboost_hurdle": "XGBoost Hurdle NB2",
    "xgboost_hurdle_poisson": "XGBoost Hurdle Poisson",
    "xgboost_hurdle_tweedie": "XGBoost Hurdle Tweedie",
    "xgb_count_hurdle": "SBC Router: XGB Count+Hurdle",
    "router_xgb_count_hurdle": "SBC Router: XGB Count+Hurdle",
    "router_glm_emp": "SBC Router: GLM + Empirical",
    "router_glm_emp95": "SBC Router: GLM + Emp-95",
    "router_cb_hurdle": "SBC Router: CB + Hurdle",
    "router_cb_emp": "SBC Router: CB + Empirical",
    "empirical_trailing": "Empirical Trailing (56d)",
    "empirical_seasonal": "Empirical Seasonal (8w)",
}

POLICY_LABELS: dict[str, str] = {
    # King's Formula baselines
    "kings_trailing_ceil": "King's Formula (Ceil)",
    "kings_trailing_round": "King's Formula (Round)",
    "kings_seasonal_round": "King's Seasonal (Round)",
    # Hybrid Forecast Cycle-Stock + King's SS
    "fcst_kings_glm_hurdle_ceil": "Fcst+King's: Hurdle GLM (Ceil)",
    "fcst_kings_glm_hurdle_round": "Fcst+King's: Hurdle GLM (Round)",
    "fcst_kings_catboost_ceil": "Fcst+King's: CatBoost (Ceil)",
    "fcst_kings_catboost_round": "Fcst+King's: CatBoost (Round)",
    "fcst_kings_xgboost_ceil": "Fcst+King's: XGB Quantile (Ceil)",
    "fcst_kings_xgboost_round": "Fcst+King's: XGB Quantile (Round)",
    "fcst_kings_xgb_count_hurdle_ceil": "Fcst+King's: XGB Router (Ceil)",
    "fcst_kings_xgb_count_hurdle_round": "Fcst+King's: XGB Router (Round)",
    # DDLT Convolution policies
    "ddlt_glm": "DDLT: GLM (Ceil)",
    "ddlt_glm_hurdle": "DDLT: Hurdle GLM (Ceil)",
    "ddlt_glm_hurdle_round": "DDLT: Hurdle GLM (Round)",
    "ddlt_catboost": "DDLT: CatBoost (Ceil)",
    "ddlt_catboost_round": "DDLT: CatBoost (Round)",
    "ddlt_xgboost": "DDLT: XGB Quantile (Ceil)",
    "ddlt_xgboost_round": "DDLT: XGB Quantile (Round)",
    "ddlt_xgb_count_hurdle": "DDLT: XGB Router (Ceil)",
    "ddlt_xgb_count_hurdle_round": "DDLT: XGB Router (Round)",
    "ddlt_empirical_trailing": "DDLT: Empirical Trailing",
    "ddlt_empirical_seasonal": "DDLT: Empirical Seasonal",
    # Newsvendor policies
    "nv_kings_ceil": "King's Newsvendor (Ceil)",
    "nv_kings_round": "King's Newsvendor (Round)",
    "nv_xgb_mean_kings_ceil": "XGB-Mean + King's (Ceil)",
    "nv_xgb_mean_kings_round": "XGB-Mean + King's (Round)",
    "nv_ddlt_glm_hurdle": "DDLT Hurdle GLM (Ceil)",
    "nv_ddlt_glm_hurdle_round": "DDLT Hurdle GLM (Round)",
    "nv_ddlt_xgboost": "DDLT XGB Quantile (Ceil)",
    "nv_ddlt_xgboost_round": "DDLT XGB Quantile (Round)",
    "nv_ddlt_xgb_count_hurdle": "DDLT XGB Router (Ceil)",
    "nv_ddlt_xgb_count_hurdle_round": "DDLT XGB Router (Round)",
}

POLICY_FAMILY_LABELS: dict[str, str] = {
    "kings_formula": "Classical King's Formula",
    "forecast_kings": "Hybrid Forecast + King's SS",
    "ddlt_convolution": "Exact DDLT Convolution",
    "pure_kings": "Classical King's Formula",
    "xgboost_mean_kings": "XGBoost Mean + King's SS",
    "glm_hurdle_ddlt": "DDLT: Zero-Hurdle GLM",
    "xgboost_quantile_ddlt": "DDLT: XGBoost Multi-Quantile",
    "xgb_count_hurdle_ddlt": "DDLT: SBC-Routed XGB Count+Hurdle",
}

LEAD_TIME_LABELS: dict[str, str] = {
    "deterministic_short": "Deterministic Short (L=2d)",
    "short_concentrated": "Short Concentrated",
    "right_skewed": "Right-Skewed",
    "deterministic_long": "Deterministic Long",
    "long_symmetric": "Long Symmetric",
    "uniform_wide": "Uniform Wide",
    "bimodal_disrupted": "Bimodal Disrupted",
}

LEAD_TIME_ORDER: tuple[str, ...] = tuple(LEAD_TIME_LABELS.keys())

SCENARIO_LABELS: dict[str, str] = {
    "retail_realistic": "Retail Realistic",
    "high_contrast_portfolio": "High-Contrast Portfolio",
    "perishable_high_holding": "Perishable (High Holding)",
    "service_critical_high_penalty": "Service-Critical (High Penalty)",
    "homogeneous_control": "Homogeneous Control",
}

SCENARIO_ORDER: tuple[str, ...] = tuple(SCENARIO_LABELS.keys())

BUDGET_ORDER: tuple[str, ...] = (
    "tightness_65pct",
    "tightness_80pct",
    "tightness_95pct",
    "unconstrained",
)

BUDGET_LABELS: dict[str, str] = {
    "tightness_65pct": "65% Budget Cap",
    "tightness_80pct": "80% Budget Cap",
    "tightness_95pct": "95% Budget Cap",
    "unconstrained": "Unconstrained",
}

BUDGET_SHORT_LABELS: dict[str, str] = {
    "tightness_65pct": "65% Cap",
    "tightness_80pct": "80% Cap",
    "tightness_95pct": "95% Cap",
    "unconstrained": "Unconstr.",
}

REGIME_LABELS: dict[str, str] = {
    "smooth": "Smooth (Low ADI, Low CV²)",
    "erratic": "Erratic (Low ADI, High CV²)",
    "intermittent": "Intermittent (High ADI, Low CV²)",
    "lumpy": "Lumpy (High ADI, High CV²)",
}


def fmt_model(raw: object) -> str:
    s = str(raw)
    return MODEL_LABELS.get(s, s.replace("_", " ").title())


def fmt_policy(raw: object) -> str:
    s = str(raw)
    return POLICY_LABELS.get(s, s.replace("_", " "))


def fmt_policy_family(raw: object) -> str:
    s = str(raw)
    return POLICY_FAMILY_LABELS.get(s, s.replace("_", " ").title())


def fmt_lead_time(raw: object) -> str:
    s = str(raw)
    return LEAD_TIME_LABELS.get(s, s.replace("_", " ").title())


def fmt_scenario(raw: object) -> str:
    s = str(raw)
    return SCENARIO_LABELS.get(s, s.replace("_", " ").title())


def fmt_budget(raw: object, *, short: bool = False) -> str:
    s = str(raw)
    table = BUDGET_SHORT_LABELS if short else BUDGET_LABELS
    return table.get(s, s.replace("_", " ").title())


def fmt_group(raw: object) -> str:
    s = str(raw)
    if s == "overall":
        return "All SKUs (Overall)"
    if s.startswith("cat_id="):
        return f"Category: {s.split('=', 1)[1]}"
    if s.startswith("demand_regime_name="):
        reg = s.split("=", 1)[1]
        return f"SBC Regime: {reg.title()}"
    return REGIME_LABELS.get(s, s.replace("_", " ").title())


def fmt_target(raw: object) -> str:
    s = str(raw)
    if s == "all_horizons":
        return "All Daily Horizons (Pooled)"
    if s == "horizon_sum":
        return "14-Day Horizon Sum"
    if s.startswith("target_t_plus_"):
        h = s.removeprefix("target_t_plus_")
        return f"Day t+{int(h):02d}"
    return s


def is_kings_baseline(policy: str) -> bool:
    return policy.startswith(("kings_", "nv_kings_"))


def is_hybrid_kings(policy: str) -> bool:
    return policy.startswith(("fcst_kings_", "nv_xgb_mean_kings_"))


# Maximally perceptually distinct qualitative palette (avoiding monochromatic blue/teal ramps)
DISTINCT_PALETTE: tuple[str, ...] = (
    "#1d4ed8",  # Royal Blue
    "#dc2626",  # Crimson Red
    "#16a34a",  # Emerald Green
    "#d97706",  # Amber Gold
    "#7c3aed",  # Vivid Violet
    "#0891b2",  # Cerulean Cyan
    "#db2777",  # Hot Magenta
    "#65a30d",  # Lime Olive
    "#92400e",  # Saddle Brown
    "#334155",  # Charcoal Slate
    "#ea580c",  # Flame Orange
    "#4338ca",  # Deep Indigo
    "#0f766e",  # Pine Teal
    "#ca8a04",  # Ochre Gold
    "#be123c",  # Ruby
    "#9333ea",  # Amethyst
)

# Explicit (color, dash_spec, marker_type, thickness) per policy so no two curves look alike
POLICY_VISUALS: dict[str, tuple[str, bool | str, str, float]] = {
    # Newsvendor policies (10 distinct hues + dash/marker differentiation)
    "nv_kings_ceil": ("#334155", "7,3", "square", 1.9),
    "nv_kings_round": ("#92400e", "2,2.5", "square", 1.9),
    "nv_xgb_mean_kings_ceil": ("#ea580c", "7,3", "cross", 1.9),
    "nv_xgb_mean_kings_round": ("#db2777", "2,2.5", "cross", 1.9),
    "nv_ddlt_glm_hurdle": ("#16a34a", False, "circle", 2.5),
    "nv_ddlt_glm_hurdle_round": ("#0891b2", "7,3", "circle", 2.4),
    "nv_ddlt_xgb_count_hurdle": ("#1d4ed8", False, "circle", 2.6),
    "nv_ddlt_xgb_count_hurdle_round": ("#7c3aed", "7,3", "circle", 2.5),
    "nv_ddlt_xgboost": ("#dc2626", False, "circle", 2.5),
    "nv_ddlt_xgboost_round": ("#ca8a04", "7,3", "circle", 2.4),
    # King's Formula baselines
    "kings_trailing_ceil": ("#334155", "7,3", "square", 1.9),
    "kings_trailing_round": ("#92400e", "2,2.5", "square", 1.9),
    "kings_seasonal_round": ("#4d7c0f", "5,2,1.5,2", "square", 1.9),
    # Hybrid Forecast + King's SS
    "fcst_kings_glm_hurdle_ceil": ("#c2410c", "7,3", "cross", 1.8),
    "fcst_kings_glm_hurdle_round": ("#d97706", "2,2.5", "cross", 1.8),
    "fcst_kings_catboost_ceil": ("#e11d48", "7,3", "cross", 1.8),
    "fcst_kings_catboost_round": ("#c026d3", "2,2.5", "cross", 1.8),
    "fcst_kings_xgboost_ceil": ("#0e7490", "7,3", "cross", 1.8),
    "fcst_kings_xgboost_round": ("#ea580c", "2,2.5", "cross", 1.9),
    "fcst_kings_xgb_count_hurdle_ceil": ("#4338ca", "7,3", "cross", 1.8),
    "fcst_kings_xgb_count_hurdle_round": ("#db2777", "2,2.5", "cross", 1.9),
    # Exact DDLT Convolution policies
    "ddlt_glm": ("#166534", False, "circle", 2.4),
    "ddlt_glm_hurdle": ("#16a34a", False, "circle", 2.5),
    "ddlt_glm_hurdle_round": ("#0284c7", False, "circle", 2.5),
    "ddlt_catboost": ("#ca8a04", False, "circle", 2.4),
    "ddlt_catboost_round": ("#65a30d", False, "circle", 2.5),
    "ddlt_xgboost": ("#dc2626", False, "circle", 2.5),
    "ddlt_xgboost_round": ("#b45309", "7,3", "circle", 2.4),
    "ddlt_xgb_count_hurdle": ("#1d4ed8", False, "circle", 2.6),
    "ddlt_xgb_count_hurdle_round": ("#7c3aed", False, "circle", 2.6),
    "ddlt_empirical_trailing": ("#475569", "7,3", "circle", 2.0),
    "ddlt_empirical_seasonal": ("#78350f", "2,2.5", "circle", 2.0),
}


def policy_visual_spec(policy: str, fallback_idx: int = 0) -> tuple[str, bool | str, float, str]:
    """Return `(color, dashed, thickness, marker)` with guaranteed distinct hues."""
    if policy in POLICY_VISUALS:
        color, dashed, marker, thick = POLICY_VISUALS[policy]
        return (color, dashed, thick, marker)
    color = DISTINCT_PALETTE[fallback_idx % len(DISTINCT_PALETTE)]
    if is_kings_baseline(policy):
        return (color, "7,3", 1.9, "square")
    if is_hybrid_kings(policy):
        return (color, "2,2.5", 1.9, "cross")
    return (color, False, 2.5, "circle")


def model_visual_spec(fallback_idx: int) -> tuple[str, bool | str, str]:
    """Return `(color, dashed, marker)` for multi-model forecast/calibration curves."""
    markers = ("circle", "square", "cross")
    dashes: tuple[bool | str, ...] = (False, "7,3", "2,2.5")
    color = DISTINCT_PALETTE[fallback_idx % len(DISTINCT_PALETTE)]
    tier = (fallback_idx // 5) % 3
    return (color, dashes[tier] if fallback_idx >= 8 else False, markers[fallback_idx % 3] if fallback_idx >= 6 else "circle")
