"""FastAPI backend for the §4.6 Austin Animal Center (>30-day stay) Intake Triage Web App."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from train_model import (
    AGE_COL,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_DISPLAY_NAMES,
    age_group_series,
    prepare_features,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
DASHBOARD_PATH = ARTIFACTS_DIR / "dashboard_data.json"

app = FastAPI(title="AAC Long-Stay (>30d) Intake Triage API", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_STATE: dict[str, Any] = {}


def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    if "bundle" not in _STATE:
        if not BUNDLE_PATH.exists() or not DASHBOARD_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifacts not found. Run `python train_model.py` in ml_web_app/ first.",
            )
        try:
            bundle = joblib.load(BUNDLE_PATH)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Failed to deserialize model_bundle.joblib under scikit-learn=={sklearn.__version__}. "
                    "Install pinned ml_web_app/requirements.txt (scikit-learn==1.7.2) or run `python train_model.py`."
                ),
            ) from exc
        expected_sk = bundle.get("sklearn_version")
        if expected_sk and expected_sk != sklearn.__version__:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"scikit-learn version mismatch: bundle built with {expected_sk}, "
                    f"current runtime is {sklearn.__version__}. Use pinned ml_web_app/requirements.txt "
                    "or run `python train_model.py` to rebuild artifacts for this environment."
                ),
            )
        _STATE["bundle"] = bundle
        _STATE["dashboard"] = json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
        _STATE["weekly_df"] = pd.DataFrame(_STATE["dashboard"]["weekly_records"])
    return _STATE["bundle"], _STATE["dashboard"]


class IntakePredictRequest(BaseModel):
    animal_type: str = Field(..., pattern="^(Dog|Cat)$")
    age_days: float = Field(..., ge=0, le=9000)
    intake_type: str
    intake_condition: str
    sex_upon_intake: str
    breed: str
    color: str
    intake_month: int = Field(..., ge=1, le=12)
    intake_weekday: str
    intake_hour: int = Field(..., ge=0, le=23)


def _compute_group_percentile(bundle: dict[str, Any], animal_type: str, age_days: float, score: float) -> tuple[str, float, float]:
    age_grp = str(age_group_series(pd.Series([age_days])).iloc[0])
    key = f"{animal_type}|{age_grp}"
    rate = float(bundle["species_age_rates"].get(key, bundle["base_rate"]))
    sorted_arr = bundle["species_age_sorted_scores"].get(key)
    if sorted_arr is None or len(sorted_arr) == 0:
        pct = 0.5
    else:
        lower = float(np.searchsorted(sorted_arr, score, side="left"))
        upper = float(np.searchsorted(sorted_arr, score, side="right"))
        pct = (lower + upper) / (2.0 * len(sorted_arr))
    return age_grp, rate, pct


def _triage_recommendations(req: IntakePredictRequest, prob: float, cv_thresh: float, train_thresh: float) -> list[str]:
    actions: list[str] = []
    if prob >= train_thresh:
        actions.append("Mức ưu tiên cao (vượt ngưỡng Top 15% trên tập huấn luyện): Đưa hồ sơ vào danh sách rà soát sớm trong đợt tổng hợp tuần.")
    elif prob >= cv_thresh:
        actions.append("Cần theo dõi sớm (vượt ngưỡng Top 15% kiểm định chéo CV-OOF): Theo dõi tiến độ chuyển trại hoặc nhận nuôi trước mốc 14 ngày.")
    else:
        actions.append("Nguy cơ lưu trú dài ngày ở mức thấp–trung bình: Xử lý theo quy trình tiếp nhận thông thường.")

    if req.animal_type == "Cat" and req.age_days < 60:
        actions.append("Mèo con dưới 2 tháng tuổi: Kiểm tra sớm khả năng bố trí gia đình nuôi tạm (foster), đặc biệt trong giai đoạn cao điểm mùa hè.")
    if req.animal_type == "Dog" and req.age_days >= 365 and prob < train_thresh:
        actions.append("Chó trưởng thành (>=1 tuổi): Lưu ý kết quả từ §4.6 cho thấy mô hình toàn cục có thể cho xác suất thấp hơn nhóm mèo con; cân nhắc đối chiếu thêm quy tắc theo nhóm tuổi nếu cần ưu tiên nhóm này.")
    if req.intake_condition in {"Nursing", "Injured", "Sick", "Pregnant"}:
        actions.append(f"Tình trạng tiếp nhận '{req.intake_condition}': Cần ưu tiên đánh giá thú y sớm do thời gian chăm sóc và phục hồi thường kéo dài thời gian lưu trú.")
    if req.sex_upon_intake in {"Intact Male", "Intact Female"}:
        actions.append("Chưa triệt sản (Intact): Sắp xếp lịch triệt sản sớm để tránh gián đoạn điều kiện xuất trại hoặc nhận nuôi.")
    return actions


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    _, dash = load_artifacts()
    return {
        "summary": dash["summary"],
        "unseen_metrics": dash["unseen_metrics"],
        "pr_curves": dash["pr_curves"],
        "permutation_importance": dash["permutation_importance"],
        "vocab": dash["vocab"],
        "presets": dash["presets"],
        "weeks": dash["weeks"],
        "excluded_leakage_groups": dash["excluded_leakage_groups"],
    }


@app.post("/api/predict")
def predict_single(req: IntakePredictRequest) -> dict[str, Any]:
    bundle, _ = load_artifacts()
    row_dict = {
        AGE_COL: req.age_days,
        "intake_hour": req.intake_hour,
        "intake_month": req.intake_month,
        "intake_weekday": req.intake_weekday,
        "animal_type": req.animal_type,
        "intake_type": req.intake_type,
        "intake_condition": req.intake_condition,
        "sex_upon_intake": req.sex_upon_intake,
        "breed": req.breed,
        "color": req.color,
    }
    X_row = prepare_features(pd.DataFrame([row_dict]))
    hgb_prob = float(bundle["hgb_model"].predict_proba(X_row)[0, 1])
    logreg_prob = float(bundle["logreg_model"].predict_proba(X_row)[0, 1])
    age_grp, sp_age_rate, group_pct = _compute_group_percentile(bundle, req.animal_type, req.age_days, hgb_prob)

    # Single-feature ablation against training median/modal baseline profile
    baseline = bundle["baseline_profile"]
    ablations: list[dict[str, Any]] = []
    ablation_rows = []
    for col in FEATURE_COLS:
        mod = dict(row_dict)
        mod[col] = baseline[col]
        ablation_rows.append(mod)
    X_ablate = prepare_features(pd.DataFrame(ablation_rows))
    ablate_probs = bundle["hgb_model"].predict_proba(X_ablate)[:, 1]
    for col, alt_prob in zip(FEATURE_COLS, ablate_probs):
        delta_pp = (hgb_prob - float(alt_prob)) * 100.0
        ablations.append({
            "feature": col,
            "label": FEATURE_DISPLAY_NAMES[col],
            "input_value": str(row_dict[col]),
            "baseline_value": str(baseline[col]),
            "delta_pp": round(delta_pp, 2),
        })
    ablations.sort(key=lambda x: abs(x["delta_pp"]), reverse=True)

    cv_thresh = float(bundle["cv_oof_thresh"])
    train_thresh = float(bundle["train_thresh"])
    if hgb_prob >= train_thresh:
        tier = "Nguy cơ cao (Top 15% tập huấn luyện)"
        tier_code = "high"
    elif hgb_prob >= cv_thresh:
        tier = "Cần theo dõi sớm (Vượt ngưỡng kiểm định chéo)"
        tier_code = "medium"
    else:
        tier = "Nguy cơ thấp – trung bình"
        tier_code = "low"

    return {
        "hgb_prob": round(hgb_prob, 4),
        "logreg_prob": round(logreg_prob, 4),
        "species_age_rate": round(sp_age_rate, 4),
        "group_percentile": round(group_pct, 4),
        "age_group": age_grp,
        "base_rate": round(float(bundle["base_rate"]), 4),
        "cv_oof_thresh": round(cv_thresh, 4),
        "train_thresh": round(train_thresh, 4),
        "flagged_cv": hgb_prob >= cv_thresh,
        "flagged_train": hgb_prob >= train_thresh,
        "risk_tier": tier,
        "tier_code": tier_code,
        "feature_impacts": ablations,
        "recommendations": _triage_recommendations(req, hgb_prob, cv_thresh, train_thresh),
    }


@app.get("/api/simulate")
def simulate_weekly(
    quota_pct: float = Query(15.0, ge=5.0, le=35.0),
    week: str = Query("ALL"),
    live_only: bool = Query(True),
    selected_rule: str = Query("Global Model Score"),
) -> dict[str, Any]:
    load_artifacts()
    df: pd.DataFrame = _STATE["weekly_df"].copy()
    capacity = quota_pct / 100.0

    week_sizes = df.groupby("week").size()
    quota_map = np.floor(capacity * week_sizes).astype(int)

    pool = df.loc[df["live_at_release"]].copy() if live_only else df.copy()
    pool_sizes = pool.groupby("week").size()
    effective_quota = np.minimum(quota_map, pool_sizes).fillna(0).astype(int)

    adult_dog_mask = df["animal_type"].eq("Dog") & df["age_days"].ge(365)
    total_positives = int(df["stay_gt_30"].sum())
    total_adult_pos = int((df["stay_gt_30"].eq(1) & adult_dog_mask).sum())

    if week != "ALL":
        if week not in set(df["week"]):
            raise HTTPException(status_code=400, detail=f"Invalid week '{week}'.")
        sub_df = df.loc[df["week"] == week]
        total_positives = int(sub_df["stay_gt_30"].sum())
        total_adult_pos = int((sub_df["stay_gt_30"].eq(1) & (sub_df["animal_type"].eq("Dog") & sub_df["age_days"].ge(365))).sum())

    rules = [
        ("Global Model Score", "raw_score", False),
        ("Species × Age Rule", "training_age_rate", False),
        ("Longest Wait", "intake_datetime", True),
        ("Within-Group Percentile", "group_percentile", False),
    ]
    rule_meta = {label: (col, asc) for label, col, asc in rules}
    if selected_rule not in rule_meta:
        selected_rule = "Global Model Score"

    rule_picks: dict[str, pd.Series] = {}
    summary_rules: list[dict[str, Any]] = []
    weekly_gain_series: list[dict[str, Any]] = []

    for label, col, asc in rules:
        sort_cols = [col, "intake_datetime"] if col != "intake_datetime" else ["intake_datetime"]
        sort_asc = [asc, True] if col != "intake_datetime" else True
        ranked = pool.sort_values(sort_cols, ascending=sort_asc, kind="stable")
        rank_in_week = ranked.groupby("week").cumcount()
        picked = rank_in_week < ranked["week"].map(effective_quota)
        picked_full = picked.reindex(df.index, fill_value=False)
        rule_picks[label] = picked_full

        eval_mask = picked_full if week == "ALL" else (picked_full & df["week"].eq(week))
        alerts = int(eval_mask.sum())
        detected = int((eval_mask & df["stay_gt_30"].eq(1)).sum())
        false_alerts = int((eval_mask & df["stay_gt_30"].eq(0)).sum())
        stale_alerts = int((eval_mask & ~df["live_at_release"]).sum())
        adult_detected = int((eval_mask & df["stay_gt_30"].eq(1) & adult_dog_mask).sum())
        med_delay = float(df.loc[eval_mask, "delay_hours"].median()) if alerts > 0 else 0.0

        summary_rules.append({
            "rule": label,
            "alerts": alerts,
            "detected_gt_30": detected,
            "false_alerts": false_alerts,
            "stale_alerts": stale_alerts,
            "precision_pct": round((100.0 * detected / alerts) if alerts else 0.0, 1),
            "recall_pct": round((100.0 * detected / total_positives) if total_positives else 0.0, 1),
            "adult_dogs_detected": adult_detected,
            "adult_dog_recall_pct": round((100.0 * adult_detected / total_adult_pos) if total_adult_pos else 0.0, 1),
            "median_delay_hours": round(med_delay, 1),
        })

    # Weekly paired comparison series across all 38 weeks
    global_hits_w = (rule_picks["Global Model Score"] & df["stay_gt_30"].eq(1)).groupby(df["week"]).sum()
    age_hits_w = (rule_picks["Species × Age Rule"] & df["stay_gt_30"].eq(1)).groupby(df["week"]).sum()
    selected_hits_w = (rule_picks[selected_rule] & df["stay_gt_30"].eq(1)).groupby(df["week"]).sum()
    for wk in sorted(df["week"].unique()):
        g_h = int(global_hits_w.get(wk, 0))
        a_h = int(age_hits_w.get(wk, 0))
        s_h = int(selected_hits_w.get(wk, 0))
        weekly_gain_series.append({
            "week": wk,
            "global_hits": g_h,
            "age_rule_hits": a_h,
            "selected_hits": s_h,
            "gain": g_h - a_h,
            "diff_vs_global": s_h - g_h,
            "quota": int(effective_quota.get(wk, 0)),
        })

    # Subgroup breakdown by (animal_type, age_group) for the selected rule
    scope_mask = pd.Series(True, index=df.index) if week == "ALL" else df["week"].eq(week)
    scope_df = df.loc[scope_mask].copy()
    scope_picked = rule_picks[selected_rule].loc[scope_mask]
    total_selected_alerts = int(scope_picked.sum())
    age_order = ["<2 mo", "2–6 mo", "6–12 mo", "1–3 yr", "3+ yr"]
    subgroup_breakdown: list[dict[str, Any]] = []
    for sp in ["Cat", "Dog"]:
        for ag in age_order:
            grp_mask = scope_df["animal_type"].eq(sp) & scope_df["age_group"].eq(ag)
            n_cases = int(grp_mask.sum())
            n_pos = int((grp_mask & scope_df["stay_gt_30"].eq(1)).sum())
            n_alerts = int((grp_mask & scope_picked).sum())
            n_det = int((grp_mask & scope_picked & scope_df["stay_gt_30"].eq(1)).sum())
            subgroup_breakdown.append({
                "animal_type": sp,
                "age_group": ag,
                "total_cases": n_cases,
                "positives_gt_30": n_pos,
                "alerts_assigned": n_alerts,
                "alert_share_pct": round((100.0 * n_alerts / total_selected_alerts) if total_selected_alerts else 0.0, 1),
                "detected_gt_30": n_det,
                "recall_pct": round((100.0 * n_det / n_pos) if n_pos else 0.0, 1),
                "precision_pct": round((100.0 * n_det / n_alerts) if n_alerts else 0.0, 1),
                "is_adult_dog": sp == "Dog" and ag in {"1–3 yr", "3+ yr"},
            })

    # Inspectable row list (week-level top 40, or top 25 flagged sample rows across 38 weeks for selected_rule)
    sel_col, sel_asc = rule_meta[selected_rule]
    inspect_rows: list[dict[str, Any]] = []
    if week != "ALL":
        sub = scope_df.copy()
        sub["flagged_global"] = rule_picks["Global Model Score"].loc[scope_mask].to_numpy()
        sub["flagged_age_rule"] = rule_picks["Species × Age Rule"].loc[scope_mask].to_numpy()
        sub["flagged_selected"] = scope_picked.to_numpy()
        sort_cols = ["flagged_selected", sel_col, "intake_datetime"] if sel_col != "intake_datetime" else ["flagged_selected", "intake_datetime"]
        sort_asc = [False, sel_asc, True] if sel_col != "intake_datetime" else [False, True]
        sub = sub.sort_values(sort_cols, ascending=sort_asc, kind="stable").head(40)
    else:
        sub = scope_df.loc[scope_picked].copy()
        sub["flagged_global"] = rule_picks["Global Model Score"].loc[sub.index].to_numpy()
        sub["flagged_age_rule"] = rule_picks["Species × Age Rule"].loc[sub.index].to_numpy()
        sub["flagged_selected"] = True
        sort_cols = [sel_col, "intake_datetime"] if sel_col != "intake_datetime" else ["intake_datetime"]
        sort_asc = [sel_asc, True] if sel_col != "intake_datetime" else True
        sub = sub.sort_values(sort_cols, ascending=sort_asc, kind="stable").head(25)

    for _, r in sub.iterrows():
        inspect_rows.append({
            "animal_id": r["animal_id"],
            "intake_datetime": r["intake_datetime"],
            "animal_type": r["animal_type"],
            "age_group": r["age_group"],
            "intake_type": r["intake_type"],
            "intake_condition": r["intake_condition"],
            "breed": r["breed"],
            "raw_score_pct": round(float(r["raw_score"]) * 100.0, 1),
            "age_rule_pct": round(float(r["training_age_rate"]) * 100.0, 1),
            "group_percentile_pct": round(float(r["group_percentile"]) * 100.0, 1),
            "flagged_global": bool(r["flagged_global"]),
            "flagged_age_rule": bool(r["flagged_age_rule"]),
            "flagged_selected": bool(r["flagged_selected"]),
            "actual_days": r["time_in_shelter_days"],
            "actual_gt_30": bool(r["stay_gt_30"]),
            "outcome_type": r["outcome_type"],
            "live_at_release": bool(r["live_at_release"]),
        })

    return {
        "quota_pct": quota_pct,
        "week": week,
        "live_only": live_only,
        "selected_rule": selected_rule,
        "total_eligible": int(len(scope_df)),
        "total_positives": total_positives,
        "total_adult_dog_positives": total_adult_pos,
        "rules": summary_rules,
        "weekly_gain_series": weekly_gain_series,
        "subgroup_breakdown": subgroup_breakdown,
        "inspect_rows": inspect_rows,
    }


@app.get("/api/sample_csv")
def download_sample_csv() -> PlainTextResponse:
    _, dash = load_artifacts()
    sample_df = pd.DataFrame(dash["sample_csv_rows"])
    csv_text = sample_df.to_csv(index=False)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=aac_intake_batch_sample.csv"},
    )


@app.post("/api/batch_predict")
async def batch_predict(
    file: UploadFile = File(...),
    quota_pct: float = Form(15.0),
) -> dict[str, Any]:
    bundle, _ = load_artifacts()
    quota_pct = max(5.0, min(50.0, float(quota_pct)))
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc tệp CSV: {exc}") from exc

    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Tệp CSV thiếu các cột thông tin tiếp nhận bắt buộc: {', '.join(missing)}",
        )
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Tệp CSV không có dòng dữ liệu nào.")

    X_batch = prepare_features(df)
    probs = bundle["hgb_model"].predict_proba(X_batch)[:, 1]
    logreg_probs = bundle["logreg_model"].predict_proba(X_batch)[:, 1]

    work = df.copy()
    work["hgb_score"] = probs
    work["logreg_score"] = logreg_probs
    if "animal_id" not in work.columns:
        work["animal_id"] = [f"INTAKE-{i+1:03d}" for i in range(len(work))]

    work = work.sort_values("hgb_score", ascending=False, kind="stable").reset_index(drop=True)
    n_rows = len(work)
    n_flag = max(1, int(np.floor((quota_pct / 100.0) * n_rows)))
    work["rank"] = np.arange(1, n_rows + 1)
    work["flagged_by_quota"] = work["rank"] <= n_flag
    work["flagged_cv_thresh"] = work["hgb_score"] >= bundle["cv_oof_thresh"]

    rows_out = []
    for _, r in work.iterrows():
        rows_out.append({
            "rank": int(r["rank"]),
            "animal_id": str(r["animal_id"]),
            "animal_type": str(r["animal_type"]),
            "age_days": round(float(r[AGE_COL]), 1) if pd.notna(r[AGE_COL]) else None,
            "intake_type": str(r["intake_type"]),
            "intake_condition": str(r["intake_condition"]),
            "sex_upon_intake": str(r["sex_upon_intake"]),
            "breed": str(r["breed"]),
            "color": str(r["color"]),
            "hgb_prob_pct": round(float(r["hgb_score"]) * 100.0, 1),
            "logreg_prob_pct": round(float(r["logreg_score"]) * 100.0, 1),
            "flagged_by_quota": bool(r["flagged_by_quota"]),
            "flagged_cv_thresh": bool(r["flagged_cv_thresh"]),
        })

    return {
        "filename": file.filename,
        "total_rows": n_rows,
        "quota_pct": quota_pct,
        "flagged_count": n_flag,
        "cv_oof_thresh_pct": round(float(bundle["cv_oof_thresh"]) * 100.0, 1),
        "rows": rows_out,
    }
