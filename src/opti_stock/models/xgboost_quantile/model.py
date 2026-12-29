"""Serializable `XGBoostQuantileModel` container."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd

from opti_stock.models.catboost_quantile import GLOBAL_MODEL_KEY, HorizonStackSpec
from opti_stock.models.contracts import quantile_col_name
from opti_stock.models.xgboost_quantile.helpers import (
    XGBoostBoosterBundle,
    resolve_xgboost_device,
)


@dataclass
class XGBoostQuantileModel:
    """
    Serializable container holding fitted global multi-horizon ``XGBoostBoosterBundle`` models
    (one per partition group under ``GLOBAL_MODEL_KEY = "__global__"``) and its
    :class:`HorizonStackSpec` metadata.
    """

    quantiles: tuple[float, ...]
    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple, dict[str, XGBoostBoosterBundle]] = field(default_factory=dict)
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

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Return a tidy DataFrame of XGBoost feature importances across all groups."""
        rows = []
        for group_key, group_models in self.models.items():
            for target, bundle in group_models.items():
                label = "all_horizons" if target == GLOBAL_MODEL_KEY else target
                for feat, imp in zip(bundle.feature_names_, bundle.get_feature_importance(importance_type)):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, group_key)),
                            "target": label,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "xgboost") -> None:
        """Save all ``xgboost.Booster`` models as ``.ubj`` files plus ``<prefix>_meta.json`` in ``out_dir``."""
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
            for target, bundle in group_models.items():
                suffix = "global" if target == GLOBAL_MODEL_KEY else target
                file_name = f"{prefix}_{group_str}_{suffix}.ubj"
                bundle.booster.save_model(str(out_dir / file_name))
                meta["models"].append(
                    {
                        "group_key": [str(k) for k in group_key],
                        "target": target,
                        "file": file_name,
                        "feature_names": list(bundle.feature_names),
                        "cat_categories": bundle.cat_categories,
                        "best_iteration": bundle.get_best_iteration(),
                        "best_score": bundle.best_score,
                        "device": bundle.device,
                        "target_transform": bundle.target_transform,
                        "anchor_col": bundle.anchor_col,
                        "anchor_is_log1p": bundle.anchor_is_log1p,
                        "offset_zero": bundle.offset_zero,
                        "offset_pos": bundle.offset_pos,
                    }
                )
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "xgboost", device: str | None = "auto") -> "XGBoostQuantileModel":
        """Reconstruct an :class:`XGBoostQuantileModel` from ``<prefix>_meta.json`` and ``.ubj`` files."""
        import xgboost as xgb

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
        resolved_dev = resolve_xgboost_device(device)
        for entry in meta["models"]:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / entry["file"]))
            bst.set_param({"device": resolved_dev})
            default_fnames = (
                stack_spec.stacked_num_cols + stack_spec.stacked_cat_cols
                if stack_spec is not None
                else list(meta["feature_cols"]) + list(meta["cat_feature_cols"])
            )
            bundle = XGBoostBoosterBundle(
                booster=bst,
                feature_names=list(entry.get("feature_names", default_fnames)),
                cat_categories={str(k): list(v) for k, v in entry.get("cat_categories", {}).items()},
                best_iteration=int(entry.get("best_iteration", max(0, bst.num_boosted_rounds() - 1))),
                best_score=entry.get("best_score"),
                device=resolved_dev,
                target_transform=str(entry.get("target_transform", "none")),
                anchor_col=entry.get("anchor_col"),
                anchor_is_log1p=bool(entry.get("anchor_is_log1p", True)),
                offset_zero=entry.get("offset_zero"),
                offset_pos=entry.get("offset_pos"),
            )
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = bundle
        return obj
