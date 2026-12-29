"""Serializable `XGBoostCountModel` container."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd

from opti_stock.models.catboost_count import _group_key_str
from opti_stock.models.catboost_quantile import HorizonStackSpec
from opti_stock.models.xgboost_count.stages import XGBoostStageBundle
from opti_stock.models.xgboost_quantile import resolve_xgboost_device


@dataclass
class XGBoostCountModel:
    """
    Fitted container for :class:`XGBoostCountForecaster` and :class:`XGBoostHurdleForecaster`.

    ``models[group_key]`` holds ``{"mean": XGBoostStageBundle}`` (standard count) or
    ``{"zero": XGBoostStageBundle, "positive": XGBoostStageBundle}`` (zero-hurdle).
    ``alpha_table[group_key_str][regime_str]`` holds per-horizon NB2 / ZTNB2 dispersions
    (``0.0`` = Poisson), with ``"__all__"`` storing the regime-pooled fallback.
    """

    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    stack_spec: HorizonStackSpec
    distribution: str = "nbinom"
    hurdle: bool = False
    mean_objective: str = "count:poisson"
    train_groups: list[str] = field(default_factory=list)
    alpha_group_col: str | None = "demand_regime"
    models: dict[tuple, dict[str, XGBoostStageBundle]] = field(default_factory=dict)
    alpha_table: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    constants: dict[str, dict[str, float]] = field(default_factory=dict)

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Tidy feature importances for every fitted stage (``"mean"``, ``"zero"``, ``"positive"``)."""
        rows = []
        for key, stages in self.models.items():
            for stage, bundle in stages.items():
                for feat, imp in zip(bundle.feature_names_, bundle.get_feature_importance(importance_type)):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, key)),
                            "stage": stage,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "xgboost_count") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "stack_spec": self.stack_spec.to_dict(),
            "distribution": self.distribution,
            "hurdle": self.hurdle,
            "mean_objective": self.mean_objective,
            "train_groups": self.train_groups,
            "alpha_group_col": self.alpha_group_col,
            "alpha_table": self.alpha_table,
            "constants": self.constants,
            "models": [],
        }
        for key, stages in self.models.items():
            gstr = "_".join(str(k) for k in key) or "all"
            for stage, bundle in stages.items():
                fname = f"{prefix}_{gstr}_{stage}.ubj"
                bundle.booster.save_model(str(out_dir / fname))
                meta["models"].append(
                    {
                        "group_key": [str(k) for k in key],
                        "stage": stage,
                        "file": fname,
                        "feature_names": list(bundle.feature_names),
                        "cat_categories": bundle.cat_categories,
                        "best_iteration": bundle.get_best_iteration(),
                        "best_score": bundle.best_score,
                        "device": bundle.device,
                        "objective": bundle.objective,
                        "anchor_col": bundle.anchor_col,
                        "anchor_is_log1p": bundle.anchor_is_log1p,
                        "margin_zero": bundle.margin_zero,
                        "margin_scale": bundle.margin_scale,
                    }
                )
        (out_dir / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        out_dir: Path | str,
        prefix: str = "xgboost_count",
        device: str | None = "auto",
    ) -> "XGBoostCountModel":
        import xgboost as xgb

        out_dir = Path(out_dir)
        meta_path = out_dir / f"{prefix}_meta.json"
        if not meta_path.exists():
            alt = "xgboost_hurdle" if prefix == "xgboost_count" else "xgboost_count"
            if (out_dir / f"{alt}_meta.json").exists():
                meta_path = out_dir / f"{alt}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stack_spec = HorizonStackSpec.from_dict(meta["stack_spec"])
        obj = cls(
            target_cols=list(meta["target_cols"]),
            feature_cols=list(meta["feature_cols"]),
            cat_feature_cols=list(meta["cat_feature_cols"]),
            stack_spec=stack_spec,
            distribution=str(meta["distribution"]),
            hurdle=bool(meta["hurdle"]),
            mean_objective=str(meta.get("mean_objective", "count:poisson")),
            train_groups=list(meta["train_groups"]),
            alpha_group_col=meta.get("alpha_group_col"),
            alpha_table={
                g: {r: [float(a) for a in v] for r, v in d.items()} for g, d in meta["alpha_table"].items()
            },
            constants={g: {k: float(v) for k, v in d.items()} for g, d in meta.get("constants", {}).items()},
        )
        resolved_dev = resolve_xgboost_device(device)
        default_fnames = stack_spec.stacked_num_cols + stack_spec.stacked_cat_cols
        for entry in meta["models"]:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / entry["file"]))
            bst.set_param({"device": resolved_dev})
            stage = str(entry["stage"])
            default_obj = "binary:logistic" if stage == "zero" else obj.mean_objective
            bundle = XGBoostStageBundle(
                booster=bst,
                stage=stage,
                feature_names=list(entry.get("feature_names", default_fnames)),
                cat_categories={str(k): list(v) for k, v in entry.get("cat_categories", {}).items()},
                best_iteration=int(entry.get("best_iteration", max(0, bst.num_boosted_rounds() - 1))),
                best_score=entry.get("best_score"),
                device=resolved_dev,
                objective=str(entry.get("objective", default_obj)),
                anchor_col=entry.get("anchor_col"),
                anchor_is_log1p=bool(entry.get("anchor_is_log1p", True)),
                margin_zero=entry.get("margin_zero"),
                margin_scale=entry.get("margin_scale"),
            )
            obj.models.setdefault(tuple(entry["group_key"]), {})[stage] = bundle
        return obj
