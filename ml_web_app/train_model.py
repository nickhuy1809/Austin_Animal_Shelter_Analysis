"""Train and serialize the §4.6 Austin Animal Center (>30-day stay) ML models and simulation data."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = BASE_DIR.parent / "data" / "processed" / "aac_intakes_outcomes_clean.csv"
DATA_PATH = PROCESSED_DATA_PATH if PROCESSED_DATA_PATH.exists() else (BASE_DIR.parent / "aac_intakes_outcomes_clean.csv")
ARTIFACTS_DIR = BASE_DIR / "artifacts"

AGE_COL = "age_upon_intake_(days)"
ID_COL = "animal_id"
DATE_COL = "intake_datetime"
TARGET_COL = "stay_gt_30"
HORIZON = pd.Timedelta(days=30)
CAPACITY = 0.15
SEED = 96
TEST_START = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2017-10-01")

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

FEATURE_DISPLAY_NAMES = {
    AGE_COL: "Intake age (days)",
    "intake_hour": "Intake hour",
    "intake_month": "Intake month",
    "intake_weekday": "Intake weekday",
    "animal_type": "Species (Dog / Cat)",
    "intake_type": "Intake type",
    "intake_condition": "Intake condition",
    "sex_upon_intake": "Sex / sterilization at intake",
    "breed": "Breed",
    "color": "Coat color",
}


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize intake feature dtypes consistently across training, batch CSV, and single inference."""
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


def downsample_pr_curve(y_true: np.ndarray, y_score: np.ndarray, max_points: int = 90) -> list[dict[str, float]]:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pts = np.column_stack([recall[::-1], precision[::-1]])
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
        pts = pts[idx]
    return [{"recall": round(float(r), 4), "precision": round(float(p), 4)} for r, p in pts]


def numeric_steps(scale: bool) -> list[tuple[str, Pipeline, list[str]]]:
    age = [("fill", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p))]
    hour = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        age.append(("scale", StandardScaler()))
        hour.append(("scale", StandardScaler()))
    return [("age", Pipeline(age), [AGE_COL]), ("hour", Pipeline(hour), ["intake_hour"])]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH, low_memory=False)
    raw[DATE_COL] = pd.to_datetime(raw[DATE_COL])
    raw["outcome_datetime"] = pd.to_datetime(raw["outcome_datetime"])

    pets = raw.loc[raw["animal_type"].isin(["Dog", "Cat"])].copy()
    valid = pets.loc[
        ~pets["datetime_swapped_suspect"]
        & ~pets["duplicate_conflict"]
        & ~pets["overlapping_stay"]
    ].copy()
    cohort = (
        valid.loc[valid[DATE_COL].ge("2014-01-01") & valid[DATE_COL].lt(TEST_END)]
        .sort_values(DATE_COL, kind="stable")
        .reset_index(drop=True)
    )
    stay = cohort["outcome_datetime"] - cohort[DATE_COL]
    assert stay.ge(pd.Timedelta(0)).all()
    cohort[TARGET_COL] = stay.gt(HORIZON).astype(int)

    train = cohort.loc[cohort[DATE_COL].lt(TEST_START - HORIZON)].reset_index(drop=True)
    test = cohort.loc[cohort[DATE_COL].ge(TEST_START)].reset_index(drop=True)
    new_id = ~test[ID_COL].isin(train[ID_COL])

    # Expanding time-series CV folds with 30-day label embargo & unseen-ID validation
    splits = []
    for start in pd.to_datetime(["2015-07-01", "2016-01-01", "2016-07-01"]):
        stop = start + pd.DateOffset(months=6)
        fit_idx = np.flatnonzero(train[DATE_COL].lt(start - HORIZON))
        val_period = train[DATE_COL].ge(start) & train[DATE_COL].lt(stop)
        val_idx = np.flatnonzero(val_period & ~train[ID_COL].isin(train.iloc[fit_idx][ID_COL]))
        splits.append((fit_idx, val_idx))

    X_train = prepare_features(train)
    y_train = train[TARGET_COL].to_numpy()
    X_test = prepare_features(test)
    y_test = test[TARGET_COL].to_numpy()

    linear_prep = ColumnTransformer(
        numeric_steps(scale=True)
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
    tree_prep = ColumnTransformer(
        numeric_steps(scale=False)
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

    baseline = Pipeline([("model", DummyClassifier(strategy="prior"))])
    linear = Pipeline([
        ("prep", linear_prep),
        ("model", LogisticRegression(solver="liblinear", max_iter=500, random_state=SEED)),
    ])
    tree = Pipeline([
        ("prep", tree_prep),
        (
            "model",
            HistGradientBoostingClassifier(
                categorical_features=[False] * len(NUMERIC_COLS) + [True] * len(CATEGORICAL_COLS),
                early_stopping=False,
                l2_regularization=1.0,
                random_state=SEED,
            ),
        ),
    ])

    searches = {
        "Logistic Regression": GridSearchCV(
            linear,
            {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
            scoring="average_precision",
            cv=splits,
            n_jobs=1,
            error_score="raise",
        ),
        "HistGradientBoosting": GridSearchCV(
            tree,
            {"model__max_leaf_nodes": [4, 7, 15, 31], "model__max_iter": [50, 100, 200]},
            scoring="average_precision",
            cv=splits,
            n_jobs=1,
            error_score="raise",
        ),
    }

    models: dict[str, Pipeline] = {"Dummy": baseline.fit(X_train, y_train)}
    cv_scores = {}
    best_params = {}
    with warnings.catch_warnings(), threadpool_limits(limits=4):
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.linear_model\._logistic")
        for name, search in searches.items():
            search.fit(X_train, y_train)
            models[name] = search.best_estimator_
            cv_scores[name] = float(search.best_score_)
            best_params[name] = search.best_params_
            print(f"{name}: AP CV = {search.best_score_:.4f} | {search.best_params_}")

    # Compute out-of-fold CV 85th-percentile threshold & full-train 85th-percentile threshold
    oof_probs = []
    with warnings.catch_warnings(), threadpool_limits(limits=4):
        for fit_idx, val_idx in splits:
            fold_model = searches["HistGradientBoosting"].estimator.set_params(**best_params["HistGradientBoosting"])
            fold_model.fit(X_train.iloc[fit_idx], y_train[fit_idx])
            oof_probs.append(fold_model.predict_proba(X_train.iloc[val_idx])[:, 1])
    cv_oof_thresh = float(np.quantile(np.concatenate(oof_probs), 1.0 - CAPACITY))
    with threadpool_limits(limits=4):
        train_probs = models["HistGradientBoosting"].predict_proba(X_train)[:, 1]
        train_thresh = float(np.quantile(train_probs, 1.0 - CAPACITY))

    print(f"Thresholds -> CV OOF 85th pct: {cv_oof_thresh:.3f} | Full Train 85th pct: {train_thresh:.3f}")

    # Test set metrics
    test_scores = {
        name: model.predict_proba(X_test)[:, 1]
        for name, model in models.items()
    }
    unseen_mask = new_id.to_numpy()
    y_unseen = y_test[unseen_mask]

    unseen_metrics = []
    pr_curves = {}
    for name in ["Dummy", "Logistic Regression", "HistGradientBoosting"]:
        s_unseen = test_scores[name][unseen_mask]
        if name == "Dummy":
            prec_15 = float(y_unseen.mean())
            rec_15 = float(CAPACITY)
        else:
            k = int(np.floor(CAPACITY * len(y_unseen)))
            top_idx = np.argsort(-s_unseen, kind="stable")[:k]
            prec_15 = float(y_unseen[top_idx].mean())
            rec_15 = float(y_unseen[top_idx].sum() / y_unseen.sum())
        unseen_metrics.append({
            "model": name,
            "n": int(len(y_unseen)),
            "positive_rate": round(float(y_unseen.mean()), 4),
            "ap": round(float(average_precision_score(y_unseen, s_unseen)), 4),
            "roc_auc": round(float(roc_auc_score(y_unseen, s_unseen)), 4),
            "precision_at_15": round(prec_15, 4),
            "recall_at_15": round(rec_15, 4),
            "hits_per_100": round(prec_15 * 100, 1),
        })
        pr_curves[name] = downsample_pr_curve(y_unseen, s_unseen)
        print(
            f"Unseen IDs | {name:20s} | AP={unseen_metrics[-1]['ap']:.3f} | "
            f"ROC-AUC={unseen_metrics[-1]['roc_auc']:.3f} | P@15%={prec_15:.3f}"
        )

    # Permutation importance on unseen IDs
    with threadpool_limits(limits=4):
        perm = permutation_importance(
            models["HistGradientBoosting"],
            X_test.loc[unseen_mask],
            y_unseen,
            scoring="average_precision",
            n_repeats=8,
            random_state=SEED,
            n_jobs=1,
        )
    perm_items = []
    for col, mean_drop, sd_drop in zip(FEATURE_COLS, perm.importances_mean, perm.importances_std):
        perm_items.append({
            "feature": col,
            "label": FEATURE_DISPLAY_NAMES[col],
            "mean_ap_drop": round(float(mean_drop), 4),
            "sd_ap_drop": round(float(sd_drop), 4),
        })
    perm_items.sort(key=lambda x: x["mean_ap_drop"], reverse=True)

    # Species × age group training reference rates and sorted score arrays for percentile computation
    train_age_group = age_group_series(train[AGE_COL])
    train_ref_df = pd.DataFrame({
        "animal_type": train["animal_type"],
        "age_group": train_age_group.astype(str),
        "long_stay": y_train,
        "raw_score": train_probs,
    })
    species_age_rates: dict[str, float] = {}
    species_age_sorted_scores: dict[str, np.ndarray] = {}
    for (sp, ag), grp in train_ref_df.groupby(["animal_type", "age_group"], observed=True):
        key = f"{sp}|{ag}"
        species_age_rates[key] = float(grp["long_stay"].mean())
        species_age_sorted_scores[key] = np.sort(grp["raw_score"].to_numpy())

    # Baseline profile for single-feature local ablation
    baseline_profile = {}
    for col in NUMERIC_COLS:
        baseline_profile[col] = float(X_train[col].median())
    for col in CATEGORICAL_COLS:
        baseline_profile[col] = str(X_train[col].mode().iloc[0])

    # Build 38-week simulation records (complete Monday-Sunday weeks in Jan-Sep 2017)
    week_anchor = test[DATE_COL].dt.to_period("W-SUN").dt.start_time
    complete_week = week_anchor.ge(TEST_START) & week_anchor.add(pd.Timedelta(days=7)).le(TEST_END)
    weekly_df = test.loc[complete_week].copy()
    weekly_df["week_start"] = week_anchor.loc[complete_week]
    weekly_df["alert_at"] = weekly_df["week_start"] + pd.Timedelta(days=7)
    weekly_df["raw_score"] = test_scores["HistGradientBoosting"][complete_week.to_numpy()]
    weekly_df["logreg_score"] = test_scores["Logistic Regression"][complete_week.to_numpy()]
    weekly_df["age_group"] = age_group_series(weekly_df[AGE_COL]).astype(str)
    weekly_df["live_at_release"] = weekly_df["outcome_datetime"].gt(weekly_df["alert_at"])
    weekly_df["delay_hours"] = (weekly_df["alert_at"] - weekly_df[DATE_COL]).dt.total_seconds() / 3600.0

    # Calculate group_percentile and training_age_rate
    group_pcts = []
    age_rates = []
    for sp, ag, sc in zip(weekly_df["animal_type"], weekly_df["age_group"], weekly_df["raw_score"]):
        key = f"{sp}|{ag}"
        arr = species_age_sorted_scores[key]
        lower = np.searchsorted(arr, sc, side="left")
        upper = np.searchsorted(arr, sc, side="right")
        group_pcts.append(float((lower + upper) / (2 * len(arr))))
        age_rates.append(species_age_rates[key])
    weekly_df["group_percentile"] = group_pcts
    weekly_df["training_age_rate"] = age_rates

    # Verify default 15% live simulation matches notebook (~975 vs ~900)
    live_df = weekly_df.loc[weekly_df["live_at_release"]]
    week_sizes = weekly_df.groupby("week_start").size()
    quota_map = np.floor(CAPACITY * week_sizes).astype(int)
    live_sizes = live_df.groupby("week_start").size()
    live_quota = np.minimum(quota_map, live_sizes)

    def count_hits(rank_col: str, ascending: bool) -> tuple[int, int]:
        ranked = live_df.sort_values(
            [rank_col, DATE_COL] if rank_col != DATE_COL else [DATE_COL],
            ascending=[ascending, True] if rank_col != DATE_COL else True,
            kind="stable",
        )
        picked = ranked.groupby("week_start").cumcount() < ranked["week_start"].map(live_quota)
        return int(picked.sum()), int((picked & ranked[TARGET_COL].eq(1)).sum())

    g_alerts, g_hits = count_hits("raw_score", False)
    s_alerts, s_hits = count_hits("training_age_rate", False)
    print(f"38-week 15% live check -> Alerts: {g_alerts:,} | Global hits: {g_hits:,} | Species×Age hits: {s_hits:,} (gain: {g_hits - s_hits:+d})")

    weekly_records = []
    for _, r in weekly_df.iterrows():
        weekly_records.append({
            "animal_id": str(r[ID_COL]),
            "week": r["week_start"].strftime("%Y-%m-%d"),
            "intake_datetime": r[DATE_COL].strftime("%Y-%m-%d %H:%M"),
            "outcome_datetime": r["outcome_datetime"].strftime("%Y-%m-%d %H:%M"),
            "time_in_shelter_days": round(float(r["time_in_shelter_days"]), 1),
            "outcome_type": str(r["outcome_type"]) if pd.notna(r["outcome_type"]) else "Unknown",
            "animal_type": str(r["animal_type"]),
            "age_days": int(round(float(r[AGE_COL]))),
            "age_group": str(r["age_group"]),
            "intake_type": str(r["intake_type"]),
            "intake_condition": str(r["intake_condition"]),
            "sex_upon_intake": str(r["sex_upon_intake"]),
            "breed": str(r["breed"]),
            "color": str(r["color"]),
            "stay_gt_30": int(r[TARGET_COL]),
            "raw_score": round(float(r["raw_score"]), 5),
            "logreg_score": round(float(r["logreg_score"]), 5),
            "training_age_rate": round(float(r["training_age_rate"]), 5),
            "group_percentile": round(float(r["group_percentile"]), 5),
            "live_at_release": bool(r["live_at_release"]),
            "delay_hours": round(float(r["delay_hours"]), 1),
        })

    # Sample 25 real unseen test rows for CSV batch demo
    unseen_sample_df = test.loc[new_id].sample(n=25, random_state=SEED)[
        [ID_COL, *FEATURE_COLS]
    ].copy()
    sample_csv_rows = unseen_sample_df.to_dict(orient="records")

    # Vocabularies for UI dropdowns
    vocab = {
        "animal_type": ["Dog", "Cat"],
        "intake_type": sorted(train["intake_type"].dropna().astype(str).unique().tolist()),
        "intake_condition": sorted(train["intake_condition"].dropna().astype(str).unique().tolist()),
        "sex_upon_intake": sorted(train["sex_upon_intake"].dropna().astype(str).unique().tolist()),
        "intake_weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "intake_month": list(range(1, 13)),
        "breeds": train["breed"].dropna().astype(str).value_counts().head(120).index.tolist(),
        "colors": train["color"].dropna().astype(str).value_counts().head(80).index.tolist(),
    }

    presets = [
        {
            "id": "stray_nursing_kitten",
            "label": "Mèo con sơ sinh đi lạc (Nguy cơ cao)",
            "description": "Mèo con 14 ngày tuổi, tiếp nhận vào tháng 5 (cao điểm mùa mèo con), tình trạng Nursing.",
            "values": {
                "animal_type": "Cat",
                "age_upon_intake_(days)": 14,
                "intake_type": "Stray",
                "intake_condition": "Nursing",
                "sex_upon_intake": "Intact Female",
                "breed": "Domestic Shorthair Mix",
                "color": "Black",
                "intake_month": 5,
                "intake_weekday": "Saturday",
                "intake_hour": 14,
            },
        },
        {
            "id": "adult_intact_pitbull",
            "label": "Chó Pit Bull trưởng thành (Cần lưu ý)",
            "description": "Chó đực chưa triệt sản 3 tuổi, tiếp nhận dạng Stray vào cuối tuần với tình trạng bình thường.",
            "values": {
                "animal_type": "Dog",
                "age_upon_intake_(days)": 1095,
                "intake_type": "Stray",
                "intake_condition": "Normal",
                "sex_upon_intake": "Intact Male",
                "breed": "Pit Bull Mix",
                "color": "Black/White",
                "intake_month": 5,
                "intake_weekday": "Saturday",
                "intake_hour": 12,
            },
        },
        {
            "id": "injured_surrender_cat",
            "label": "Mèo chủ gửi bị thương (Nguy cơ trung bình–cao)",
            "description": "Mèo 2 tuổi do chủ gửi lại (Owner Surrender), tình trạng bị thương (Injured).",
            "values": {
                "animal_type": "Cat",
                "age_upon_intake_(days)": 730,
                "intake_type": "Owner Surrender",
                "intake_condition": "Injured",
                "sex_upon_intake": "Spayed Female",
                "breed": "Domestic Shorthair Mix",
                "color": "Brown Tabby",
                "intake_month": 8,
                "intake_weekday": "Wednesday",
                "intake_hour": 15,
            },
        },
        {
            "id": "neutered_stray_chihuahua",
            "label": "Chó nhỏ đã triệt sản (Nguy cơ thấp)",
            "description": "Chó Chihuahua 2 tuổi đã triệt sản (Neutered Male), khả năng nhận nuôi hoặc hoàn trả nhanh.",
            "values": {
                "animal_type": "Dog",
                "age_upon_intake_(days)": 730,
                "intake_type": "Stray",
                "intake_condition": "Normal",
                "sex_upon_intake": "Neutered Male",
                "breed": "Chihuahua Shorthair Mix",
                "color": "Tan/White",
                "intake_month": 2,
                "intake_weekday": "Tuesday",
                "intake_hour": 11,
            },
        },
    ]

    bundle = {
        "hgb_model": models["HistGradientBoosting"],
        "logreg_model": models["Logistic Regression"],
        "baseline_profile": baseline_profile,
        "species_age_rates": species_age_rates,
        "species_age_sorted_scores": species_age_sorted_scores,
        "cv_oof_thresh": cv_oof_thresh,
        "train_thresh": train_thresh,
        "base_rate": float(y_unseen.mean()),
        "feature_columns": FEATURE_COLS,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib", compress=3)

    dashboard_data = {
        "summary": {
            "cohort_rows": int(len(cohort)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "unseen_test_rows": int(unseen_mask.sum()),
            "unseen_positive_rate": round(float(y_unseen.mean()), 4),
            "cv_oof_thresh": round(cv_oof_thresh, 4),
            "train_thresh": round(train_thresh, 4),
            "cv_scores": {k: round(v, 4) for k, v in cv_scores.items()},
            "best_params": best_params,
            "num_weeks": int(weekly_df["week_start"].nunique()),
        },
        "unseen_metrics": unseen_metrics,
        "pr_curves": pr_curves,
        "permutation_importance": perm_items,
        "vocab": vocab,
        "presets": presets,
        "weeks": sorted(weekly_df["week_start"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "weekly_records": weekly_records,
        "sample_csv_rows": sample_csv_rows,
        "excluded_leakage_groups": [
            {"category": "Target / Thời gian lưu trú", "count": 2, "columns": "time_in_shelter, time_in_shelter_days", "reason": "Trực tiếp định nghĩa biến mục tiêu (>30 ngày)."},
            {"category": "Dữ liệu hậu kiểm (sau khi rời trại)", "count": 13, "columns": "outcome_datetime, outcome_type, outcome_subtype, age/sex_upon_outcome...", "reason": "Chỉ được ghi nhận tại thời điểm hoặc sau khi thú cưng rời trại."},
            {"category": "Thứ tự sự kiện đảo ngược", "count": 2, "columns": "intake_number, outcome_number", "reason": "Mục §1.5 chứng minh cột này đánh số ngược thời gian, làm rò rỉ thông tin các lần quay lại trong tương lai."},
            {"category": "Mã định danh & mốc chia thời gian", "count": 5, "columns": "animal_id_intake, animal_id_outcome, intake_datetime, intake_year, intake_monthyear", "reason": "Tránh mô hình ghi nhớ ID cá thể; chỉ dùng để tách tập Unseen IDs và phân chia theo thời gian."},
            {"category": "Biến dư thừa / văn bản thô", "count": 9, "columns": "age_upon_intake, date_of_birth, dob_*, count, found_location", "reason": "Đã có biến age_upon_intake_(days) chuẩn hóa; found_location quá phân mảnh và count là hằng số."},
        ],
    }

    (ARTIFACTS_DIR / "dashboard_data.json").write_text(
        json.dumps(dashboard_data, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved model_bundle.joblib and dashboard_data.json in {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
