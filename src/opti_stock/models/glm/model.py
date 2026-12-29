"""Serializable `GLMModel` container."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class GLMModel:
    """
    Serializable container for grouped, multi-horizon Poisson / Negative-Binomial GLMs.

    What it does
    ------------
    Stores fitted per-group, per-horizon GLM parameter dictionaries (`model_type`,
    `coefficients`, `alpha`) along with feature and target metadata, and provides:
    - `.to_dataframe()` / `.from_dataframe()` for round-tripping with the tabular
      DataFrame representation (`GLMForecaster.model_data`),
    - `.coefficients_table()` for inspecting a tidy long-format DataFrame of all
      regression weights across groups and horizons, and
    - `.save()` / `.load()` for clean JSON persistence (`glm_meta.json`).

    Where it is used
    ----------------
    Created by `GLMForecaster.fit`, persisted by `GLMForecaster.save`, and used by
    `GLMForecaster.predict`.
    """
    target_cols: list[str]
    feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple[str, ...], dict[str, dict[str, Any]]] = field(default_factory=dict)
    horizon_feature_cols: dict[str, list[str]] = field(default_factory=dict)

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        """Normalizes a scalar or tuple of group column values into a tuple of strings."""
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def to_dataframe(self) -> pd.DataFrame:
        """Converts the nested `models` dictionary into a wide DataFrame with one row per group and one column per horizon."""
        rows = []
        for group_key, horizon_dict in self.models.items():
            row: dict[str, Any] = {}
            for col_name, key_val in zip(self.train_groups, group_key):
                if col_name in ("overdispersion", "positive_overdispersion", "velocity_tier", "demand_regime"):
                    try:
                        row[col_name] = int(key_val)
                    except ValueError:
                        row[col_name] = key_val
                else:
                    row[col_name] = key_val
            for target in self.target_cols:
                if target in horizon_dict:
                    row[target] = horizon_dict[target]
            rows.append(row)
        return pd.DataFrame(rows)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        target_cols: list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> "GLMModel":
        """Reconstructs a `GLMModel` from a wide DataFrame (such as `GLMForecaster.model_data` or `load_glm_model_data`)."""
        from opti_stock.time_series import _parse_serialized_dict

        if target_cols is None:
            target_cols = [c for c in df.columns if c.startswith("target_")]
        train_groups = [c for c in df.columns if c not in target_cols]
        models: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}
        inferred_features: list[str] = list(feature_cols) if feature_cols else []

        for _, row in df.iterrows():
            g_vals = tuple(str(row[c]) for c in train_groups)
            h_map: dict[str, dict[str, Any]] = {}
            for t in target_cols:
                if t in row and pd.notna(row[t]):
                    m_dict = dict(_parse_serialized_dict(row[t]))
                    coefs = dict(m_dict.get("coefficients", {}))
                    if "alpha" in coefs and m_dict.get("alpha") is None:
                        m_dict["alpha"] = float(coefs.pop("alpha"))
                        m_dict["coefficients"] = coefs
                    h_map[t] = m_dict
                    if not inferred_features:
                        inferred_features = [k for k in coefs.keys() if k != "Intercept"]
            models[g_vals] = h_map
        return cls(
            target_cols=list(target_cols),
            feature_cols=inferred_features,
            train_groups=train_groups,
            models=models,
        )

    def coefficients_table(self) -> pd.DataFrame:
        """Returns a tidy long-format DataFrame of fitted GLM coefficients across groups and horizons."""
        has_hurdle = any(
            "hurdle_coefficients" in m_dict
            for horizon_dict in self.models.values()
            for m_dict in horizon_dict.values()
        )
        rows = []
        for group_key, horizon_dict in self.models.items():
            group_info = dict(zip(self.train_groups, group_key))
            for target, m_dict in horizon_dict.items():
                model_type = m_dict.get("model_type")
                alpha = m_dict.get("alpha")
                for feat, coef in m_dict.get("coefficients", {}).items():
                    row = {
                        **group_info,
                        "target": target,
                        "model_type": model_type,
                        "alpha": alpha,
                        "feature": feat,
                        "coefficient": coef,
                    }
                    if has_hurdle:
                        row["component"] = "count"
                    rows.append(row)
                if "hurdle_coefficients" in m_dict:
                    for feat, coef in m_dict.get("hurdle_coefficients", {}).items():
                        rows.append({
                            **group_info,
                            "target": target,
                            "model_type": model_type,
                            "alpha": None,
                            "feature": feat,
                            "coefficient": coef,
                            "component": "hurdle",
                        })
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "glm") -> None:
        """Saves all group/horizon GLM parameters and feature metadata to `<out_dir>/<prefix>_meta.json`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "train_groups": self.train_groups,
            "horizon_feature_cols": self.horizon_feature_cols,
            "models": [
                {"group_key": list(k), "horizons": v}
                for k, v in self.models.items()
            ],
        }
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "glm") -> "GLMModel":
        """Loads a `GLMModel` from `<out_dir>/<prefix>_meta.json`."""
        out_dir = Path(out_dir)
        with open(out_dir / f"{prefix}_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(
            target_cols=list(meta["target_cols"]),
            feature_cols=list(meta["feature_cols"]),
            train_groups=list(meta["train_groups"]),
            horizon_feature_cols=meta.get("horizon_feature_cols", {}),
        )
        for entry in meta.get("models", []):
            obj.models[tuple(entry["group_key"])] = entry["horizons"]
        return obj
