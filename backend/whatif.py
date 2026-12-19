"""Promo what-if: "what happens if we put X on Y% off for N days?"

How a discount moves demand is measured from NoorMart's own history, not assumed:
  * every past promo window (2 years, 502 products, 6 branches) is compared with the same
    product in the same branch over the 21 non-promo days just before it, so season and
    branch size cancel out;
  * per category we fit   lift = bump * (1 - discount) ** (-elasticity)   by weighted least squares
    on log(lift) (cells = discount depth, weight = number of promo days).

Fit once with  `python whatif.py fit`  (one core) -> models/promo_elasticity.json.
`simulate()` then combines the fit with the 14-day forecast, stock on hand / on order and
the product's cost to give extra units, revenue, margin, stock-out day and the best discount.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "promo_elasticity.json"


def fit():
    import numpy as np
    import pandas as pd

    sales = pd.read_parquet(ROOT / "data" / "sales_daily.parquet", columns=["date", "branch", "sku", "demand", "promo"])
    skus = pd.read_parquet(ROOT / "data" / "skus.parquet", columns=["sku", "category"])
    sales["date"] = pd.to_datetime(sales["date"])
    sales = sales.sort_values(["branch", "sku", "date"]).reset_index(drop=True)
    # baseline: mean demand on the previous 21 non-promo days (shifted so a day never sees itself)
    nd = sales["demand"].where(sales["promo"] == 0)
    sales["base"] = nd.groupby([sales["branch"], sales["sku"]]).transform(lambda s: s.shift(1).rolling(21, min_periods=10).mean())
    # carry the pre-promo baseline through the promo window
    sales["base"] = sales["base"].where(sales["promo"] == 0)
    sales["base"] = sales.groupby(["branch", "sku"], sort=False)["base"].ffill()
    p = sales[(sales["promo"] > 0) & (sales["base"] > 0.5)].merge(skus, on="sku")
    p["disc"] = p["promo"].round(2)
    cells = p.groupby(["category", "disc"]).agg(n=("demand", "size"), dem=("demand", "sum"), base=("base", "sum")).reset_index()
    cells["lift"] = cells["dem"] / cells["base"]
    out = {"method": "pre-promo baseline (21 non-promo days), weighted log-linear fit per category",
           "fitted_on": f"{sales['date'].min().date()} .. {sales['date'].max().date()}",
           "promo_days": int(len(p)), "categories": {}}
    for cat, c in cells.groupby("category"):
        x = -np.log(1 - c["disc"].to_numpy())
        y = np.log(c["lift"].to_numpy())
        w = c["n"].to_numpy().astype(float)
        X = np.column_stack([np.ones_like(x), x])
        W = np.diag(w)
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
        pred = X @ beta
        resid = y - pred
        r2 = 1 - (w * resid ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
        out["categories"][cat] = {
            "bump": round(float(math.exp(beta[0])), 4), "elasticity": round(float(beta[1]), 3),
            "r2": round(float(r2), 3), "rmse_pct": round(float(math.sqrt((w * resid ** 2).sum() / w.sum())) * 100, 1),
            "promo_days": int(c["n"].sum()),
            "cells": [{"discount": float(r.disc), "lift": round(float(r.lift), 3), "days": int(r.n)} for r in c.itertuples()],
        }
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out["categories"].items():
        print(f"{k:22s} e={v['elasticity']:.2f} bump={v['bump']:.2f} r2={v['r2']:.2f} err={v['rmse_pct']}%")


_fit = None


def elasticity():
    global _fit
    if _fit is None:
        _fit = json.loads(OUT.read_text())
    return _fit


def lift(cat: str, d: float) -> float:
    if d <= 0:
        return 1.0
    c = elasticity()["categories"][cat]
    return c["bump"] * (1 - d) ** (-c["elasticity"])


def simulate(q, sku: str, branch: str, discount: float, days: int, start: int = 0, funded: float = 0.0):
    """q = copilot.q. Returns the full scenario (base vs promo), a discount sweep and stock check.
    funded = share of the discount the supplier pays back (trade promotion), 0..1."""
    info = q("SELECT sku, name, brand, category, size, unit_cost_ratio, base_price FROM skus WHERE sku = %s", sku)
    if not info:
        raise KeyError(sku)
    info = info[0]
    bs = [branch] if branch != "all" else [r["branch"] for r in q("SELECT branch FROM branches")]
    fc = q("""SELECT date, sum(forecast) units, avg(price) price FROM forecast_14d
              WHERE sku = %s AND branch = ANY(%s) GROUP BY 1 ORDER BY 1""", sku, bs)
    stock = q("""SELECT sum(on_hand) on_hand, sum(on_order) on_order, max(lead_days) lead_days, min(supplier_name) supplier
                 FROM reorder_plan WHERE sku = %s AND branch = ANY(%s)""", sku, bs)[0]
    price = float(fc[0]["price"]) if fc else float(info["base_price"])
    cost = price * float(info["unit_cost_ratio"])
    cat = info["category"]
    days = max(1, min(days, 14 - start))

    def scenario(d):
        rows, tot = [], {"units": 0.0, "revenue": 0.0, "margin": 0.0}
        for i, r in enumerate(fc):
            on = start <= i < start + days
            m = lift(cat, d) if on else 1.0
            u = float(r["units"]) * m
            p = price * (1 - d) if on else price
            unit_cost = cost - (price * d * funded if on else 0.0)
            rows.append({"date": r["date"], "units": round(u, 1), "promo": on})
            tot["units"] += u
            tot["revenue"] += u * p
            tot["margin"] += u * (p - unit_cost)
        return rows, tot

    base_rows, base = scenario(0)
    promo_rows, promo = scenario(discount)
    avail = float(stock["on_hand"] or 0) + float(stock["on_order"] or 0)

    def runs_out(rows):
        left = avail
        for r in rows:
            left -= r["units"]
            if left < 0:
                return r["date"]
        return None

    sweep = []
    for k in range(0, 41, 5):
        _, t = scenario(k / 100)
        sweep.append({"discount": k / 100, "units": round(t["units"]), "revenue": round(t["revenue"]), "margin": round(t["margin"])})
    best = max(sweep, key=lambda s: s["margin"])
    c = elasticity()["categories"][cat]
    need = max(0.0, promo["units"] - avail)
    return {
        "product": {**info, "price": round(price), "cost": round(cost), "margin_pct": round(1 - cost / price, 3)},
        "branch": branch, "discount": discount, "days": days, "start": start, "funded": funded,
        "lift": round(lift(cat, discount), 3),
        "base": {k: round(v) for k, v in base.items()}, "promo": {k: round(v) for k, v in promo.items()},
        "daily": [{"date": a["date"], "base": a["units"], "promo": b["units"], "on": b["promo"]} for a, b in zip(base_rows, promo_rows)],
        "stock": {"on_hand": int(stock["on_hand"] or 0), "on_order": int(stock["on_order"] or 0), "lead_days": stock["lead_days"],
                  "supplier": stock["supplier"], "runs_out_base": runs_out(base_rows), "runs_out_promo": runs_out(promo_rows),
                  "extra_to_order": math.ceil(need)},
        "sweep": sweep, "best_discount": best["discount"],
        "evidence": {"category": cat, "elasticity": c["elasticity"], "bump": c["bump"], "r2": c["r2"], "error_pct": c["rmse_pct"],
                     "promo_days": c["promo_days"], "cells": c["cells"]},
    }


if __name__ == "__main__" and sys.argv[1:] == ["fit"]:
    fit()
