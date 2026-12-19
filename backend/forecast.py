"""Demand forecasting for every SKU x branch, 14 days ahead (LightGBM on the GPU).

One global model. Every feature is known at least 14 days before the target
day (sales lags >= 14 days, plus the calendar, planned promotions and prices),
so the same model serves the whole 1-14 day horizon.

Stock-out days are left out of training: on those days sales are lower than
demand, and learning from them would teach the model to under-order.

Evaluation is against the TRUE demand the simulator kept:
  * Ramadan 2026 backtest  (train < 2026-01-15, test 2026-02-01 .. 2026-03-31)
  * last quarter            (train < 2026-06-15, test 2026-07-01 .. 2026-09-30)
Baseline = what NoorMart uses today: a 28-day moving average of sales.

Then an inventory replay with the true demand compares the old ordering rule
with ordering from the forecast (lost sales, stock held, waste-prone days).

Run: systemd-run --user -p Nice=19 -p CPUQuota=100% ... python forecast.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"
H = 14
EID_FITR = pd.to_datetime(["2025-03-31", "2026-03-20"])
EID_ADHA = pd.to_datetime(["2025-06-07", "2026-05-27"])
RAMADAN_START = pd.to_datetime(["2025-03-01", "2026-02-18"])

PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=127,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, max_bin=63, device_type="gpu", num_threads=1, verbose=-1, seed=7)


def days_to(dates: pd.Series, events: pd.DatetimeIndex, cap=40):
    d = dates.to_numpy()[:, None] - events.to_numpy()[None, :]
    until = -(d / np.timedelta64(1, "D"))
    until = np.where(until >= 0, until, np.inf).min(1)
    return np.minimum(until, cap)


def build_frame(s: pd.DataFrame | None = None):
    if s is None:
        s = pd.read_parquet(DATA / "sales_daily.parquet")
    s["date"] = pd.to_datetime(s["date"])
    skus = pd.read_parquet(DATA / "skus.parquet")
    cal = pd.read_parquet(DATA / "calendar.parquet")
    cal["date"] = pd.to_datetime(cal["date"])
    s = s.sort_values(["branch", "sku", "date"]).reset_index(drop=True)
    g = s.groupby(["branch", "sku"], sort=False)["units"]
    stocked_out = s["lost_units"] > 0
    # lags in "clean" sales: stock-out days are replaced by NaN so they don't drag the averages down
    clean = s["units"].where(~stocked_out)
    gc = clean.groupby([s["branch"], s["sku"]], sort=False)
    for k in (14, 21, 28, 35, 42, 364):
        s[f"lag{k}"] = g.shift(k).astype("float32")
    sh = gc.shift(H)
    grp = [s["branch"], s["sku"]]
    for w in (7, 28, 91):
        s[f"mean{w}"] = sh.groupby(grp, sort=False).transform(lambda x, w=w: x.rolling(w, min_periods=max(2, w // 3)).mean()).astype("float32")
    # the store's current rule: 28-day average of yesterday-backwards sales (stock-out days included)
    s["naive_now"] = g.transform(lambda x: x.shift(1).rolling(28, min_periods=7).mean()).astype("float32")
    s["std28"] = sh.groupby(grp, sort=False).transform(lambda x: x.rolling(28, min_periods=7).std()).astype("float32")
    s["promo_lag_mean28"] = s.groupby(["branch", "sku"], sort=False)["promo"].transform(lambda x: x.shift(H).rolling(28, min_periods=1).mean()).astype("float32")
    s["price_rel"] = (s["price"] / s.groupby(["branch", "sku"], sort=False)["price"].transform(lambda x: x.shift(H).rolling(91, min_periods=1).max())).astype("float32")

    s = s.merge(cal[["date", "dow", "dom", "month", "ramadan", "eid_holiday", "sale_event"]], on="date", how="left")
    # days past the simulated calendar (live forecasts): plain days, no festival
    s["dow"] = s["dow"].fillna(s["date"].dt.dayofweek)
    s["dom"] = s["dom"].fillna(s["date"].dt.day)
    s["month"] = s["month"].fillna(s["date"].dt.month)
    s["ramadan"] = s["ramadan"].fillna(False)
    s["eid_holiday"] = s["eid_holiday"].fillna(False)
    s["sale_event"] = s["sale_event"].notna().astype("int8")
    s["ramadan"] = s["ramadan"].astype("int8")
    s["eid_holiday"] = s["eid_holiday"].astype("int8")
    dates = s["date"]
    uniq = pd.Series(dates.unique())
    feats = pd.DataFrame({"date": uniq,
                          "to_fitr": days_to(uniq, EID_FITR), "to_adha": days_to(uniq, EID_ADHA)})
    # day number inside Ramadan (0 outside)
    feats["ramadan_day"] = 0
    for st in RAMADAN_START:
        dd = (uniq - st).dt.days
        feats.loc[(dd >= 0) & (dd < 31), "ramadan_day"] = dd[(dd >= 0) & (dd < 31)] + 1
    s = s.merge(feats, on="date", how="left")
    s = s.merge(skus[["sku", "category", "base_price", "popularity", "shelf_life_days", "house_brand", "aisle"]], on="sku", how="left")
    for c in ("branch", "sku", "category"):
        s[c] = s[c].astype("category")
    s["house_brand"] = s["house_brand"].astype("int8")
    s["sku_id"] = s["sku"].cat.codes.astype("int32")   # GPU allows <= 256 bins per categorical, so the SKU goes in as a number
    s["stocked_out"] = stocked_out.to_numpy()
    return s


FEATURES = ["branch", "category", "sku_id", "dow", "dom", "month", "ramadan", "ramadan_day", "eid_holiday", "to_fitr", "to_adha",
            "sale_event", "promo", "price", "price_rel", "temp_c", "base_price", "popularity", "shelf_life_days", "house_brand", "aisle",
            "lag14", "lag21", "lag28", "lag35", "lag42", "lag364", "mean7", "mean28", "mean91", "std28", "promo_lag_mean28"]


def wape(y, p):
    return float(np.abs(y - p).sum() / max(y.sum(), 1))


def train(df, cut, rounds=None, valid_days=28):
    tr = df[(df.date < cut) & ~df.stocked_out & df.mean91.notna()]
    va_cut = cut - pd.Timedelta(days=valid_days)
    fit, val = tr[tr.date < va_cut], tr[tr.date >= va_cut]
    dfit = lgb.Dataset(fit[FEATURES], fit["units"], free_raw_data=True)
    if rounds is None:
        dval = lgb.Dataset(val[FEATURES], val["units"], reference=dfit)
        m = lgb.train(PARAMS, dfit, 3000, valid_sets=[dval], callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
        return m, m.best_iteration
    dall = lgb.Dataset(tr[FEATURES], tr["units"])
    return lgb.train(PARAMS, dall, rounds), rounds


def evaluate(m, df, start, end, name):
    te = df[(df.date >= start) & (df.date <= end)].copy()
    te["pred"] = m.predict(te[FEATURES])
    te["naive"] = te["naive_now"]   # what the store's rule assumes today (28-day average of sales)
    out = {"period": name, "start": str(start.date()), "end": str(end.date()), "rows": int(len(te)),
           "wape_model": round(wape(te.demand.to_numpy(), te.pred.to_numpy()), 4),
           "wape_baseline": round(wape(te.demand.to_numpy(), te.naive.fillna(0).to_numpy()), 4),
           "bias_model": round(float(te.pred.sum() / te.demand.sum() - 1), 4),
           "bias_baseline": round(float(te.naive.fillna(0).sum() / te.demand.sum() - 1), 4)}
    # weekly totals per SKU x branch — what ordering actually needs
    te["week"] = te.date.dt.to_period("W")
    w = te.groupby(["branch", "sku", "week"], observed=True)[["demand", "pred", "naive"]].sum()
    out["weekly_wape_model"] = round(wape(w.demand.to_numpy(), w.pred.to_numpy()), 4)
    out["weekly_wape_baseline"] = round(wape(w.demand.to_numpy(), w.naive.to_numpy()), 4)
    cat = te.groupby("category", observed=True).apply(lambda x: pd.Series({
        "model": wape(x.demand.to_numpy(), x.pred.to_numpy()), "baseline": wape(x.demand.to_numpy(), x.naive.fillna(0).to_numpy())}))
    out["by_category"] = cat.round(4).reset_index().to_dict("records")
    print(json.dumps({k: v for k, v in out.items() if k != "by_category"}), flush=True)
    return out, te


def replay(te, name):
    """Inventory replay with the TRUE demand: old rule vs AI forecast. Same lead times, same review."""
    skus = pd.read_parquet(DATA / "skus.parquet")
    sup = pd.read_parquet(DATA / "suppliers.parquet").set_index("supplier")
    lead = skus.set_index("sku")["supplier"].map(sup["lead_days"])
    te = te.sort_values(["branch", "sku", "date"])
    res = {}
    for policy in ("baseline", "model"):
        lost = held = demand_total = 0.0
        for (b, sku), x in te.groupby(["branch", "sku"], observed=True):
            L = int(lead[sku])
            dem = x.demand.to_numpy(float)
            fc = (x.pred if policy == "model" else x.naive.fillna(x.demand.mean())).to_numpy(float)
            sd = max(float(np.std(dem[:28])) if len(dem) > 7 else 1.0, 0.5)
            stock = float(dem[:L + 7].sum())
            pipe = np.zeros(len(dem) + 20)
            for t in range(len(dem)):
                stock += pipe[t]
                sold = min(dem[t], stock)
                lost += dem[t] - sold
                stock -= sold
                held += stock
                cover = fc[t:t + L + 7].sum() if policy == "model" else fc[t] * (L + 6) * 1.12
                safety = 1.0 * sd * np.sqrt(L + 1) if policy == "model" else 0.0
                target = cover + safety
                if stock + pipe[t + 1:t + L + 1].sum() < (fc[t:t + L + 1].sum() + safety if policy == "model" else fc[t] * (L + 1) * 1.12):
                    pipe[t + L] += max(0.0, np.ceil(target - stock - pipe[t + 1:t + L + 1].sum()))
            demand_total += dem.sum()
        res[policy] = {"lost_share": round(lost / demand_total, 4), "avg_stock_days": round(held / demand_total, 2)}
    print(name, json.dumps(res), flush=True)
    return res


def main():
    MODELS.mkdir(exist_ok=True)
    df = build_frame()
    print("frame", df.shape, flush=True)
    metrics = {"features": FEATURES, "horizon_days": H, "evaluations": [], "replay": {}}

    m, best = train(df, pd.Timestamp("2026-01-15"))
    ev, te = evaluate(m, df, pd.Timestamp("2026-02-01"), pd.Timestamp("2026-03-31"), "Ramadan & Eid 2026")
    metrics["evaluations"].append(ev)
    metrics["replay"]["Ramadan & Eid 2026"] = replay(te, "ramadan")

    m, best2 = train(df, pd.Timestamp("2026-06-15"))
    ev, te = evaluate(m, df, pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-30"), "Jul–Sep 2026")
    metrics["evaluations"].append(ev)
    metrics["replay"]["Jul–Sep 2026"] = replay(te, "q3")

    imp = pd.Series(m.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    metrics["importance"] = (imp / imp.sum()).round(4).head(15).to_dict()

    # final model on everything for live forecasts
    final, _ = train(df, df.date.max() + pd.Timedelta(days=1), rounds=max(best, best2))
    final.save_model(str(MODELS / "forecast.txt"))
    metrics["rounds"] = int(max(best, best2))
    (MODELS / "forecast_metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
