"""
Registry-backed universal forecaster loader (`models/io.py`).

What this module does
---------------------
Reconstructs any registered :class:`BaseForecaster` (built-in or custom user-defined via
:func:`register_forecaster`) from its bundle directory ``out_dir``, plus legacy bare model
containers saved without ``forecaster_meta.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

from opti_stock.models.base import BaseForecaster, get_forecaster_class

# Maps bare container metadata filename -> registered forecaster_type for legacy bundles:
_BARE_META_LOADERS: tuple[tuple[str, str], ...] = (
    ("catboost_count_meta.json", "catboost_count"),
    ("xgboost_count_meta.json", "xgboost_count"),
    ("xgboost_hurdle_meta.json", "xgboost_hurdle"),
    ("xgboost_meta.json", "xgboost"),
    ("xgboost_mean_meta.json", "xgboost_mean"),
    ("glm_meta.json", "glm"),
)


def _is_legacy_per_horizon_catboost(out_path: Path, prefix: str = "catboost") -> bool:
    cb_meta_path = out_path / f"{prefix}_meta.json"
    if not cb_meta_path.exists():
        return False
    cb_meta = json.loads(cb_meta_path.read_text(encoding="utf-8"))
    return bool(cb_meta.get("architecture") == "per_horizon" and cb_meta.get("stack_spec") is None)


def load_forecaster(out_dir: Path | str) -> BaseForecaster:
    """
    Universal loader that inspects ``out_dir`` and reconstructs the appropriate fitted
    :class:`BaseForecaster` (or :class:`ProbabilisticForecaster`) via the forecaster registry,
    complete with its feature specification and series metadata.
    """
    out_path = Path(out_dir)
    meta_file = out_path / "forecaster_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        f_type = str(meta.get("forecaster_type", "")).strip()
        if f_type == "catboost" and _is_legacy_per_horizon_catboost(out_path, str(meta.get("prefix", "catboost"))):
            f_type = "legacy_per_horizon_catboost"
        try:
            cls = get_forecaster_class(f_type)
        except KeyError as exc:
            raise ValueError(f"Unknown forecaster_type {f_type!r} in {meta_file}.") from exc
        return cls.load(out_path)

    # Bare model container fallbacks (when model.save(...) was called directly without forecaster.save):
    if (out_path / "catboost_meta.json").exists():
        target_type = (
            "legacy_per_horizon_catboost"
            if _is_legacy_per_horizon_catboost(out_path, "catboost")
            else "catboost"
        )
        return get_forecaster_class(target_type).load(out_path)

    for bare_filename, f_type in _BARE_META_LOADERS:
        if (out_path / bare_filename).exists():
            return get_forecaster_class(f_type).load(out_path)

    raise FileNotFoundError(f"No recognized forecaster bundle found in {out_path}.")
