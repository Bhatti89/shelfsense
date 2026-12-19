"""Loyalty churn model: who is about to stop shopping at NoorMart, and why.

Snapshots on the 1st of every month. Features use only visits before the
snapshot; the label is "stops shopping (churns) within the next 60 days".
Time-based split: train on snapshots up to 2025-12, test on 2026-02 .. 2026-07
(later snapshots don't have 60 days of future yet).

Per-customer reasons come from LightGBM's SHAP contributions (pred_contrib).

Run: systemd-run --user -p Nice=19 -p CPUQuota=100% ... python churn.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"
LABEL_DAYS = 60

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.85,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, max_bin=63, device_type="gpu", num_threads=1,
              verbose=-1, seed=11)

# age/gender are left out on purpose: no causal link here, and targeting by demographics is poor practice
FEATURES = ["segment", "home_branch", "tenure_days", "recency_days", "visits_30", "visits_90", "visits_180",
            "freq_trend", "spend_30", "spend_90", "spend_trend", "avg_basket", "basket_trend", "items_avg", "missed_rate_90",
            "missed_30", "discount_rate", "gap_mean", "gap_last_ratio", "branch_comp"]

# Plain-English names the UI and copilot use when explaining a prediction.
LABELS = {"recency_days": "days since last visit", "visits_30": "visits in the last 30 days", "visits_90": "visits in the last 90 days",
          "visits_180": "visits in the last 180 days", "freq_trend": "visit frequency trend", "spend_30": "spend in the last 30 days",
          "spend_90": "spend in the last 90 days", "spend_trend": "spend trend", "avg_basket": "average basket",
          "basket_trend": "basket size trend", "items_avg": "items per visit", "missed_rate_90": "items not found on shelf",
          "missed_30": "items not found in the last 30 days", "discount_rate": "discount use", "gap_mean": "usual gap between visits",
          "gap_last_ratio": "current gap vs usual gap", "branch_comp": "competitor near home branch", "tenure_days": "membership age",
          "segment": "customer segment", "home_branch": "home branch", "age": "age", "gender": "gender"}

COMPETITOR = {"KHI-G": pd.Timestamp("2025-11-15")}


def snapshot(visits: pd.DataFrame, cust: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    alive = cust[(cust.joined < t) & (cust.churned_on.isna() | (cust.churned_on > t))].copy()
    v = visits[(visits.date < t) & (visits.date >= t - pd.Timedelta(days=180))]
    v = v[v.customer_id.isin(alive.customer_id)]
    days_before = (t - v.date).dt.days
    f = pd.DataFrame(index=alive.customer_id)
    g = v.groupby("customer_id")
    f["recency_days"] = g.date.max().rsub(t).dt.days
    for w in (30, 90, 180):
        f[f"visits_{w}"] = v[days_before <= w].groupby("customer_id").size()
    for w in (30, 90):
        f[f"spend_{w}"] = v[days_before <= w].groupby("customer_id").amount.sum()
    prev60 = v[(days_before > 30) & (days_before <= 90)].groupby("customer_id")
    f["freq_trend"] = f["visits_30"] / (prev60.size() / 2)
    f["spend_trend"] = f["spend_30"] / (prev60.amount.sum() / 2)
    f["avg_basket"] = g.amount.mean()
    b30 = v[days_before <= 30].groupby("customer_id").amount.mean()
    f["basket_trend"] = b30 / prev60.amount.mean()
    f["items_avg"] = g["items"].mean()
    v90 = v[days_before <= 90]
    f["missed_rate_90"] = v90.groupby("customer_id").missed_item.mean()
    f["missed_30"] = v[days_before <= 30].groupby("customer_id").missed_item.sum()
    f["discount_rate"] = g.used_discount.mean()
    gaps = v.sort_values("date").groupby("customer_id").date.apply(lambda x: x.diff().dt.days.mean())
    f["gap_mean"] = gaps
    f["gap_last_ratio"] = f["recency_days"] / f["gap_mean"]
    f = f.fillna({"visits_30": 0, "visits_90": 0, "visits_180": 0, "spend_30": 0, "spend_90": 0, "missed_30": 0})
    f = f.reset_index().merge(alive[["customer_id", "segment", "home_branch", "age", "gender", "joined", "churned_on"]], on="customer_id")
    f["tenure_days"] = (t - f.joined).dt.days
    f["branch_comp"] = [max(0.0, min(1.0, (t - COMPETITOR[b]).days / 45)) if b in COMPETITOR and t > COMPETITOR[b] else 0.0
                        for b in f.home_branch]
    f["snapshot"] = t
    f["label"] = (f.churned_on.notna() & (f.churned_on <= t + pd.Timedelta(days=LABEL_DAYS))).astype(int)
    for c in ("segment", "home_branch", "gender"):
        f[c] = f[c].astype("category")
    return f


def load():
    visits = pd.read_parquet(DATA / "visits.parquet")
    visits["date"] = pd.to_datetime(visits["date"])
    cust = pd.read_parquet(DATA / "customers.parquet")
    for c in ("joined", "churned_on", "drift_start"):
        cust[c] = pd.to_datetime(cust[c])
    return visits, cust


def main():
    MODELS.mkdir(exist_ok=True)
    visits, cust = load()
    snaps = pd.date_range("2025-04-01", "2026-09-01", freq="MS")
    frames = []
    for t in snaps:
        frames.append(snapshot(visits, cust, t))
        print(t.date(), len(frames[-1]), round(frames[-1].label.mean(), 4), flush=True)
    df = pd.concat(frames, ignore_index=True)
    cats = {c: sorted(df[c].astype(str).unique()) for c in ("segment", "home_branch", "gender")}
    for c, values in cats.items():
        df[c] = pd.Categorical(df[c].astype(str), categories=values)

    train_df = df[df.snapshot <= "2025-12-01"]
    val_df = df[(df.snapshot > "2025-12-01") & (df.snapshot <= "2026-01-01")]
    test_df = df[(df.snapshot >= "2026-02-01") & (df.snapshot <= "2026-07-01")]
    dtr = lgb.Dataset(train_df[FEATURES], train_df.label)
    dva = lgb.Dataset(val_df[FEATURES], val_df.label, reference=dtr)
    m = lgb.train(PARAMS, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)])
    p = m.predict(test_df[FEATURES], num_iteration=m.best_iteration)
    y = test_df.label.to_numpy()
    top = np.argsort(-p)[: max(1, len(p) // 10)]
    metrics = {"label": f"churns within {LABEL_DAYS} days", "test_snapshots": "2026-02 .. 2026-07",
               "test_rows": int(len(y)), "base_rate": round(float(y.mean()), 4),
               "auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
               "top10_precision": round(float(y[top].mean()), 4), "top10_lift": round(float(y[top].mean() / y.mean()), 2),
               "top10_recall": round(float(y[top].sum() / y.sum()), 4), "rounds": int(m.best_iteration)}
    # simple rules baseline: "hasn't visited for 2x their usual gap"
    rule = (test_df.gap_last_ratio.fillna(10) > 2).to_numpy()
    metrics["rule_precision"] = round(float(y[rule].mean()), 4)
    metrics["rule_recall"] = round(float(y[rule].sum() / y.sum()), 4)
    imp = pd.Series(m.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    metrics["importance"] = {LABELS[k]: round(float(v), 4) for k, v in (imp / imp.sum()).head(12).items()}
    print(json.dumps(metrics, indent=1), flush=True)

    final = lgb.train(PARAMS, lgb.Dataset(df[df.snapshot <= "2026-07-01"][FEATURES], df[df.snapshot <= "2026-07-01"].label),
                      m.best_iteration)
    final.save_model(str(MODELS / "churn.txt"))
    metrics["categories"] = cats
    metrics["features"] = FEATURES
    metrics["feature_labels"] = LABELS
    (MODELS / "churn_metrics.json").write_text(json.dumps(metrics, indent=1))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
