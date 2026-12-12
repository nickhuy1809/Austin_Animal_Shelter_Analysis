"""Reusable §4.6 ML feature preparation, scikit-learn pipelines, and weekly equal-budget simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

AGE_COL = "age_upon_intake_(days)"
NUMERIC_COLS = [AGE_COL, "intake_hour"]
CATEGORICAL_COLS = [
    "intake_month",
    "intake_weekday",
    "animal_type",
    "intake_type",
    "intake_condition",
    "sex_upon_intake",
    "breed",
    "color",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

AGE_EDGES = [0, 60, 180, 365, 1095, np.inf]
AGE_LABELS = ["<2 mo", "2–6 mo", "6–12 mo", "1–3 yr", "3+ yr"]


def prepare_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the 10 intake-only ML features consistently across training and inference."""
    out = df[FEATURE_COLS].copy()
    out[AGE_COL] = pd.to_numeric(out[AGE_COL], errors="coerce").clip(lower=0)
    out["intake_hour"] = pd.to_numeric(out["intake_hour"], errors="coerce").clip(lower=0, upper=23)
    for col in CATEGORICAL_COLS:
        series = out[col]
        if col == "intake_month":
            num = pd.to_numeric(series, errors="coerce")
            out[col] = num.map(lambda v: str(int(v)) if pd.notna(v) else np.nan)
        else:
            out[col] = series.where(series.notna(), np.nan).map(
                lambda v: str(v).strip() if pd.notna(v) and str(v).strip() != "" else np.nan
            )
    return out


def age_group_series(ages: pd.Series) -> pd.Series:
    return pd.cut(ages, AGE_EDGES, right=False, labels=AGE_LABELS)


def _numeric_steps(scale: bool) -> list[tuple[str, Pipeline, list[str]]]:
    age = [("fill", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p))]
    hour = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        age.append(("scale", StandardScaler()))
        hour.append(("scale", StandardScaler()))
    return [("age", Pipeline(age), [AGE_COL]), ("hour", Pipeline(hour), ["intake_hour"])]


def build_logreg_pipeline(c_value: float = 0.1, seed: int = 96) -> Pipeline:
    """Build the intake-time Logistic Regression pipeline."""
    prep = ColumnTransformer(
        _numeric_steps(scale=True)
        + [
            (
                "categories",
                Pipeline([
                    ("fill", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=60)),
                ]),
                CATEGORICAL_COLS,
            )
        ]
    )
    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(C=c_value, solver="liblinear", max_iter=500, random_state=seed)),
    ])


def build_hgb_pipeline(max_iter: int = 200, max_leaf_nodes: int = 4, seed: int = 96) -> Pipeline:
    """Build the intake-time HistGradientBoosting pipeline with native discrete categorical handling."""
    prep = ColumnTransformer(
        _numeric_steps(scale=False)
        + [
            (
                "categories",
                Pipeline([
                    ("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
                    (
                        "ordinal",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=np.nan,
                            min_frequency=60,
                            max_categories=48,
                        ),
                    ),
                ]),
                CATEGORICAL_COLS,
            )
        ]
    )
    return Pipeline([
        ("prep", prep),
        (
            "model",
            HistGradientBoostingClassifier(
                categorical_features=[False] * len(NUMERIC_COLS) + [True] * len(CATEGORICAL_COLS),
                early_stopping=False,
                l2_regularization=1.0,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                random_state=seed,
            ),
        ),
    ])


def simulate_equal_budget_weekly(
    weekly_df: pd.DataFrame,
    rank_field: str,
    ascending: bool,
    quota_by_week: pd.Series,
    date_col: str = "intake_datetime",
    week_col: str = "week",
) -> pd.Series:
    """Select top-k cases per week at a fixed weekly alert budget with deterministic tie-breaking."""
    sort_cols = [rank_field, date_col] if rank_field != date_col else [date_col]
    sort_asc = [ascending, True] if rank_field != date_col else True
    ranked = weekly_df.sort_values(sort_cols, ascending=sort_asc, kind="stable")
    rank_in_week = ranked.groupby(week_col).cumcount()
    picked = rank_in_week < ranked[week_col].map(quota_by_week)
    return picked.reindex(weekly_df.index, fill_value=False)
