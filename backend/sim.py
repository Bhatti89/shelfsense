"""NoorMart simulator: 2 years of daily sales, stock, orders, footfall and loyalty customers.

Run (single core, low priority):
  systemd-run --user -p Nice=19 -p CPUQuota=100% ... python sim.py

Writes parquet files to ../data/. The true (unconstrained) demand is kept next
to the observed sales so the forecast can be evaluated honestly, and lost sales
from stock-outs are known.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import BRANCHES, CATEGORIES, CITY_TEMP, SUPPLIERS, build_skus

OUT = Path(os.environ.get("SHELFSENSE_SIM_OUT") or Path(__file__).resolve().parent.parent / "data")
START = dt.date(2024, 10, 1)
END = dt.date(2026, 9, 30)
SEED = 2026

# --- calendar -------------------------------------------------------------
RAMADAN = [(dt.date(2025, 3, 1), dt.date(2025, 3, 30)), (dt.date(2026, 2, 18), dt.date(2026, 3, 19))]
EID_FITR = [dt.date(2025, 3, 31), dt.date(2026, 3, 20)]
EID_ADHA = [dt.date(2025, 6, 7), dt.date(2026, 5, 27)]
# Story events the copilot can discover in the data.
COMPETITOR = {"KHI-G": dt.date(2025, 11, 15)}          # a rival hypermarket opens nearby
SUPPLIER_DISRUPTION = [("SUP-BEV", dt.date(2025, 6, 10), dt.date(2025, 6, 24)),
                       ("SUP-STAPLE", dt.date(2026, 1, 12), dt.date(2026, 1, 20))]
SALE_EVENTS = [(dt.date(2024, 11, 29), dt.date(2024, 12, 1), "White Friday"),
               (dt.date(2025, 11, 28), dt.date(2025, 11, 30), "White Friday"),
               (dt.date(2025, 8, 12), dt.date(2025, 8, 14), "Azadi Sale"),
               (dt.date(2026, 8, 12), dt.date(2026, 8, 14), "Azadi Sale")]
OPEN_HOURS = list(range(9, 24))           # 9am – midnight
RAMADAN_HOURS = list(range(9, 24)) + [24]  # open till 1am in Ramadan


def in_ranges(d, ranges):
    return any(a <= d <= b for a, b in ranges)


def calendar(days):
    rows = []
    for d in days:
        ram = in_ranges(d, RAMADAN)
        # strongest shopping in the last 10 days of Ramadan and the 3 days before Eid
        pre_fitr = min([(e - d).days for e in EID_FITR if 0 < (e - d).days <= 10], default=None)
        pre_adha = min([(e - d).days for e in EID_ADHA if 0 < (e - d).days <= 7], default=None)
        eid = any(0 <= (d - e).days <= 2 for e in EID_FITR + EID_ADHA)
        sale = next((n for a, b, n in SALE_EVENTS if a <= d <= b), None)
        rows.append({
            "date": d, "dow": d.weekday(), "dom": d.day, "month": d.month,
            "ramadan": ram, "pre_eid_fitr": pre_fitr, "pre_eid_adha": pre_adha, "eid_holiday": eid,
            "sale_event": sale,
        })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    days = [START + dt.timedelta(n) for n in range((END - START).days + 1)]
    T = len(days)
    cal = calendar(days)

    skus = pd.DataFrame(build_skus())
    S = len(skus)
    branches = pd.DataFrame(BRANCHES, columns=["branch", "name", "city", "size"])
    B = len(branches)
    sup = pd.DataFrame(SUPPLIERS, columns=["supplier", "name", "lead_days", "reliability"]).set_index("supplier")
    cats = list(CATEGORIES)
    cat_idx = skus["category"].map({c: i for i, c in enumerate(cats)}).to_numpy()
    cat_par = np.array([CATEGORIES[c][3:] for c in cats], dtype=float)  # season, ram, fitr, adha, elast
    season, ram_f, fitr_f, adha_f, elast = (cat_par[cat_idx, k] for k in range(5))
    perishable = skus["shelf_life_days"].to_numpy() <= 5

    # --- weather -----------------------------------------------------------
    weather = []
    temp = np.zeros((T, B))
    for b, city in enumerate(branches["city"]):
        monthly = np.array(CITY_TEMP[city], float)
        doy = np.array([d.timetuple().tm_yday for d in days])
        # smooth curve through monthly means + AR(1) daily noise
        x = (np.arange(12) * 30.4 + 15)
        base = np.interp(doy, np.r_[x - 365, x, x + 365], np.r_[monthly, monthly, monthly])
        noise = np.zeros(T)
        for t in range(1, T):
            noise[t] = 0.75 * noise[t - 1] + rng.normal(0, 1.4)
        temp[:, b] = base + noise
    for t, d in enumerate(days):
        for b, city in enumerate(branches["city"]):
            if b == 0 or city != branches["city"][b - 1]:
                weather.append({"date": d, "city": city, "temp_c": round(float(temp[t, b]), 1)})
    # branches in the same city share weather
    for b in range(B):
        same = branches.index[branches["city"] == branches["city"][b]][0]
        temp[:, b] = temp[:, same]

    # --- base demand (units/day) per branch x sku ---------------------------
    pop = skus["popularity"].to_numpy()
    price0 = skus["base_price"].to_numpy(float)
    # cheaper items sell more units
    units_base = pop * 28.0 * (300 / np.maximum(price0, 30)) ** 0.45
    branch_cat = rng.lognormal(0, 0.18, size=(B, len(cats)))
    # Clifton/Gulberg skew premium; Faisalabad skews staples
    for b, code in enumerate(branches["branch"]):
        for c, cat in enumerate(cats):
            if code in ("KHI-C", "LHR-G") and cat in ("Chocolates & Sweets", "Frozen Food", "Ice Cream", "Oral & Skin Care"):
                branch_cat[b, c] *= 1.35
            if code == "FSD-D" and cat in ("Atta & Rice", "Cooking Oil & Ghee", "Pulses & Besan", "Sugar & Salt"):
                branch_cat[b, c] *= 1.4
    base = branches["size"].to_numpy()[:, None] * branch_cat[:, cat_idx] * units_base[None, :]
    base *= rng.lognormal(0, 0.12, size=(B, S))   # local taste per branch & sku

    # --- promotions --------------------------------------------------------
    promo = np.zeros((T, S))
    promo_rows = []
    for s in range(S):
        t = int(rng.integers(0, 90))
        while t < T:
            length = int(rng.integers(7, 15))
            disc = float(rng.choice([0.10, 0.15, 0.20, 0.25], p=[0.35, 0.3, 0.25, 0.1]))
            promo[t:t + length, s] = disc
            promo_rows.append({"sku": skus.sku[s], "start": days[t], "end": days[min(t + length, T) - 1], "discount": disc})
            t += length + int(rng.integers(50, 140))
    # chain-wide sale events: 15% off a third of the catalogue
    for a, b_, name in SALE_EVENTS:
        if a < START:
            continue
        ta, tb = (a - START).days, (b_ - START).days
        chosen = rng.choice(S, size=S // 3, replace=False)
        promo[ta:tb + 1, chosen] = np.maximum(promo[ta:tb + 1, chosen], 0.15)

    # --- day multipliers -----------------------------------------------------
    dow_f = np.array([1.0, 0.97, 0.98, 1.0, 0.94, 1.17, 1.20])[cal["dow"].to_numpy()]
    dom = cal["dom"].to_numpy()
    pay_f = np.where(dom <= 7, 1.12, np.where(dom >= 26, 0.92, 1.0))
    years = np.arange(T) / 365.0
    trend = 1.0 + 0.06 * years
    inflation = (1.006) ** (np.arange(T) / 30.4)          # 0.6% a month
    ram = cal["ramadan"].to_numpy()
    pre_fitr = cal["pre_eid_fitr"].to_numpy()
    pre_adha = cal["pre_eid_adha"].to_numpy()
    eid = cal["eid_holiday"].to_numpy()

    # --- stock policy (the "old" naive policy the AI will beat) --------------
    lead = sup.loc[skus["supplier"], "lead_days"].to_numpy()
    reli = sup.loc[skus["supplier"], "reliability"].to_numpy()
    est = base.copy()                                   # running demand estimate (28-day EWMA of sales)
    stock = np.ceil(base * (lead + 6)).astype(float)
    pipeline = np.zeros((T + 40, B, S))
    on_order = np.zeros((B, S))
    competitor = np.zeros((T, B))
    for code, d in COMPETITOR.items():
        b = branches.index[branches["branch"] == code][0]
        t0 = (d - START).days
        ramp = np.clip((np.arange(T) - t0) / 45, 0, 1)
        competitor[:, b] = ramp * 0.13                  # up to −13% sales

    disrupt = np.zeros((T, S), bool)
    for code, a, b_ in SUPPLIER_DISRUPTION:
        disrupt[(a - START).days:(b_ - START).days + 1, (skus["supplier"] == code).to_numpy()] = True

    records = []
    po_rows = []
    daily_units = np.zeros((T, B))
    stockout_rate = np.zeros((T, B, len(cats)))
    for t in range(T):
        d = days[t]
        m = dow_f[t] * pay_f[t] * trend[t]
        cat_m = np.exp(season * (temp[t][:, None] - 22) / 10)         # B x S
        if ram[t]:
            # Ramadan items rise; the effect grows toward the end of the month
            cat_m = cat_m * ram_f[None, :]
        if pre_fitr[t] is not None and not pd.isna(pre_fitr[t]):
            w = 1 - (pre_fitr[t] - 1) / 10
            cat_m = cat_m * (1 + (fitr_f - 1) * w)[None, :]
        if pre_adha[t] is not None and not pd.isna(pre_adha[t]):
            w = 1 - (pre_adha[t] - 1) / 7
            cat_m = cat_m * (1 + (adha_f - 1) * w)[None, :]
        if eid[t]:
            cat_m = cat_m * 0.55                                       # shops quiet on Eid days
        price = price0 * inflation[t] * (1 - promo[t])
        promo_m = (1 - promo[t]) ** (-elast) * np.where(promo[t] > 0, 1.08, 1.0)
        mean = base * m * cat_m * promo_m[None, :] * (1 - competitor[t][:, None])
        demand = rng.negative_binomial(6, 6 / (6 + np.maximum(mean, 1e-6)))  # over-dispersed counts

        # receive deliveries
        received = pipeline[t]
        stock += received
        on_order -= received
        sold = np.minimum(demand, stock)
        lost = demand - sold
        stock -= sold
        waste = np.zeros_like(stock)
        if perishable.any():
            waste[:, perishable] = np.floor(stock[:, perishable] * rng.uniform(0.02, 0.06, size=(B, perishable.sum())))
            stock -= waste

        # reorder: order-up-to with a naive 28-day EWMA estimate, ignores Ramadan/Eid
        est = 0.93 * est + 0.07 * sold
        s_point = est * (lead + 1) * 1.12
        S_level = est * (lead + 6) * 1.12
        position = stock + on_order
        need = (position <= s_point) & ~disrupt[t][None, :]
        qty = np.where(need, np.ceil(S_level - position), 0)
        qty = np.maximum(qty, 0)
        if qty.any():
            late = rng.random((B, S)) > reli
            delay = np.where(late, rng.integers(1, 5, size=(B, S)), 0)
            arrive = t + lead[None, :] + delay
            bi, si = np.nonzero(qty)
            np.add.at(pipeline, (arrive[bi, si], bi, si), qty[bi, si])
            on_order += qty
            # keep a sample of purchase orders (every order would be ~1M rows)
            if t % 7 == 0:
                for b_, s_ in zip(bi, si):
                    po_rows.append({"order_date": d, "branch": branches.branch[b_], "sku": skus.sku[s_],
                                    "qty": int(qty[b_, s_]), "arrival_date": days[min(arrive[b_, s_], T - 1)],
                                    "late_days": int(delay[b_, s_])})

        daily_units[t] = sold.sum(1)
        out = (stock <= 0) & (demand > 0)
        for c in range(len(cats)):
            cols = cat_idx == c
            stockout_rate[t, :, c] = (lost[:, cols] > 0).mean(1)
        rec = pd.DataFrame({
            "date": d,
            "branch": np.repeat(branches.branch.to_numpy(), S),
            "sku": np.tile(skus.sku.to_numpy(), B),
            "units": sold.ravel().astype(np.int32),
            "demand": demand.ravel().astype(np.int32),
            "lost_units": lost.ravel().astype(np.int32),
            "price": np.tile(np.round(price, 1), B).astype(np.float32),
            "promo": np.tile(promo[t], B).astype(np.float32),
            "stock_close": stock.ravel().astype(np.int32),
            "received": received.ravel().astype(np.int32),
            "waste": waste.ravel().astype(np.int32),
        })
        records.append(rec)
        if t % 60 == 0:
            print(f"day {t}/{T} {d}", flush=True)

    sales = pd.concat(records, ignore_index=True)
    sales["revenue"] = (sales.units * sales.price).astype(np.float32)
    sales["temp_c"] = np.round(np.repeat(temp, S, axis=1).ravel(), 1).astype(np.float32)

    # --- footfall & queues ---------------------------------------------------
    foot = []
    staff_plan = {h: (3 if h < 12 else 4 if h < 17 else 5) for h in range(9, 25)}
    for t, d in enumerate(days):
        hours = RAMADAN_HOURS if ram[t] else OPEN_HOURS
        if ram[t]:
            prof = np.array([0.02, 0.03, 0.04, 0.05, 0.05, 0.05, 0.06, 0.07, 0.07, 0.05, 0.03, 0.10, 0.13, 0.12, 0.08, 0.05])
        else:
            prof = np.array([0.02, 0.04, 0.05, 0.07, 0.07, 0.06, 0.06, 0.07, 0.08, 0.09, 0.10, 0.10, 0.09, 0.06, 0.04])
        prof = prof / prof.sum()
        for b in range(B):
            tx = daily_units[t, b] / rng.uniform(8.0, 9.5)
            for h, p in zip(hours, prof):
                n = rng.poisson(tx * p)
                counters = staff_plan.get(h, 3) + (1 if branches["size"][b] > 1.2 else 0)
                load = n / (counters * 30)                               # ~30 customers/hour/counter
                q = max(0.0, (load - 0.7) * 25) + rng.gamma(1.2, 0.6)
                foot.append({"date": d, "branch": branches.branch[b], "hour": h % 24,
                             "visitors": int(n * rng.uniform(1.25, 1.45)), "transactions": int(n),
                             "counters_open": counters, "avg_queue": round(q, 1),
                             "max_queue": int(round(q * rng.uniform(1.6, 2.4)))})
    footfall = pd.DataFrame(foot)

    # --- loyalty customers -----------------------------------------------------
    customers, visits = simulate_customers(rng, days, branches, cats, stockout_rate, competitor, cal)

    # --- write -----------------------------------------------------------------
    skus.to_parquet(OUT / "skus.parquet", index=False)
    branches.to_parquet(OUT / "branches.parquet", index=False)
    sup.reset_index().to_parquet(OUT / "suppliers.parquet", index=False)
    cal.to_parquet(OUT / "calendar.parquet", index=False)
    pd.DataFrame(weather).to_parquet(OUT / "weather.parquet", index=False)
    pd.DataFrame(promo_rows).to_parquet(OUT / "promotions.parquet", index=False)
    pd.DataFrame(po_rows).to_parquet(OUT / "purchase_orders_sample.parquet", index=False)
    # orders placed but not yet delivered at the end of the last day, by arrival date (the "on order" position)
    bi, si, ti = np.nonzero(pipeline[T:].transpose(1, 2, 0))
    pd.DataFrame({"branch": branches.branch.to_numpy()[bi], "sku": skus.sku.to_numpy()[si],
                  "arrival_date": [days[-1] + dt.timedelta(days=int(k) + 1) for k in ti],
                  "qty": pipeline[T:].transpose(1, 2, 0)[bi, si, ti].astype(int)}).to_parquet(OUT / "open_orders.parquet", index=False)
    sales.to_parquet(OUT / "sales_daily.parquet", index=False)
    footfall.to_parquet(OUT / "footfall_hourly.parquet", index=False)
    customers.to_parquet(OUT / "customers.parquet", index=False)
    visits.to_parquet(OUT / "visits.parquet", index=False)
    print("rows: sales", len(sales), "footfall", len(footfall), "customers", len(customers), "visits", len(visits))
    lost = sales.lost_units.sum() / sales.demand.sum()
    print(f"lost-sales share {lost:.2%}; revenue Rs {sales.revenue.sum() / 1e9:.2f} bn")


SEGMENTS = [
    # name, share, visits/week, basket Rs (median), price sensitivity
    ("Family weekly shop", 0.38, 1.3, 7500, 1.0),
    ("Daily top-up", 0.27, 3.2, 1400, 1.1),
    ("Bulk buyer", 0.10, 0.6, 21000, 1.4),
    ("Young professional", 0.17, 1.6, 2600, 0.9),
    ("Office / hostel", 0.08, 0.9, 9500, 1.2),
]
FAV = {"Family weekly shop": ["Atta & Rice", "Dairy", "Cooking Oil & Ghee", "Detergents"],
       "Daily top-up": ["Dairy", "Eggs & Bread", "Soft Drinks", "Chips & Nimko"],
       "Bulk buyer": ["Atta & Rice", "Sugar & Salt", "Cooking Oil & Ghee", "Pulses & Besan"],
       "Young professional": ["Frozen Food", "Soft Drinks", "Chocolates & Sweets", "Oral & Skin Care"],
       "Office / hostel": ["Tea & Coffee", "Biscuits", "Water", "Tissues & Paper"]}


def simulate_customers(rng, days, branches, cats, stockout_rate, competitor, cal, n0=16000, new_per_day=11):
    T = len(days)
    B = len(branches)
    cat_pos = {c: i for i, c in enumerate(cats)}
    seg_names = [s[0] for s in SEGMENTS]
    rows = []

    def make(n, joined_t):
        seg = rng.choice(len(SEGMENTS), size=n, p=[s[1] for s in SEGMENTS])
        br = rng.choice(B, size=n, p=(branches["size"] / branches["size"].sum()).to_numpy())
        out = []
        for k in range(n):
            name, _, vpw, basket, sens = SEGMENTS[seg[k]]
            out.append({"seg": seg[k], "branch": br[k], "rate": vpw / 7 * rng.lognormal(0, 0.35),
                        "basket": 0.55 * basket * rng.lognormal(0, 0.3), "sens": sens * rng.lognormal(0, 0.15),
                        "fav": [cat_pos[c] for c in FAV[name]], "joined": joined_t,
                        "age": int(rng.integers(19, 66)), "gender": rng.choice(["F", "M"], p=[0.46, 0.54])})
        return out

    pop = make(n0, 0)
    for t in range(1, T):
        pop += make(rng.poisson(new_per_day), t)
    N = len(pop)
    rate = np.array([p["rate"] for p in pop])
    joined = np.array([p["joined"] for p in pop])
    br = np.array([p["branch"] for p in pop])
    sens = np.array([p["sens"] for p in pop])
    fav = np.array([p["fav"] for p in pop])
    basket = np.array([p["basket"] for p in pop])
    # for initial members, history starts before the window: give them tenure
    tenure0 = np.where(joined == 0, rng.integers(30, 1500, size=N), 0)

    alive = np.ones(N, bool)
    drift_start = np.full(N, -1)
    churn_day = np.full(N, -1)
    bad_exp = np.zeros(N)                     # decaying count of stock-out disappointments
    reason = np.array([""] * N, dtype=object)
    dow = cal["dow"].to_numpy()
    ram = cal["ramadan"].to_numpy()
    vis_t, vis_c, vis_amt, vis_items, vis_disc, vis_so = [], [], [], [], [], []
    base_hazard = 0.00011                     # per day ≈ 4% a year when nothing goes wrong
    for t in range(T):
        active = alive & (joined <= t)
        drift = np.where(drift_start >= 0, np.clip(1 - (t - drift_start) / 90, 0, 1), 1.0)   # fades out over ~3 months
        dmult = (1.25 if dow[t] in (5, 6) else 0.95) * (0.9 if ram[t] else 1.0)
        p = np.clip(rate * drift * dmult, 0, 0.95)
        v = active & (rng.random(N) < p)
        idx = np.nonzero(v)[0]
        if len(idx):
            so = stockout_rate[t, br[idx]][np.arange(len(idx))[:, None], fav[idx]].mean(1)
            disappointed = rng.random(len(idx)) < np.clip(so * 2.5, 0, 0.9)
            bad_exp[idx] += disappointed
            # while drifting away they shop partly elsewhere: smaller baskets
            amt = basket[idx] * (0.45 + 0.55 * drift[idx]) * rng.lognormal(0, 0.35, len(idx)) * (1.006 ** (t / 30.4))
            vis_t.append(np.full(len(idx), t, np.int16)); vis_c.append(idx.astype(np.int32))
            vis_amt.append(amt.astype(np.float32))
            vis_items.append(np.maximum(1, np.round(amt / rng.uniform(260, 420, len(idx)))).astype(np.int16))
            vis_disc.append((rng.random(len(idx)) < 0.18 * sens[idx]).astype(bool))
            vis_so.append(disappointed)
        bad_exp *= 0.985
        # start drifting away: base hazard raised by disappointments, a nearby competitor, price sensitivity
        comp = competitor[t, br] / 0.13
        hz = base_hazard * (1 + 0.9 * bad_exp) * (1 + 3.0 * comp * sens) * (0.4 + 0.6 * sens ** 2)
        start = active & (drift_start < 0) & (rng.random(N) < hz)
        drift_start[start] = t
        for k in np.nonzero(start)[0]:
            r = []
            if bad_exp[k] > 1.5:
                r.append("stock-outs")
            if comp[k] > 0.3:
                r.append("competitor")
            if sens[k] > 1.25:
                r.append("prices")
            reason[k] = ", ".join(r) or "other"
        gone = active & (drift_start >= 0) & (t - drift_start >= 90)
        alive[gone] = False
        churn_day[gone] = t

    customers = pd.DataFrame({
        "customer_id": [f"C{k + 1:06d}" for k in range(N)],
        "segment": [seg_names[p["seg"]] for p in pop],
        "home_branch": branches.branch.to_numpy()[br],
        "age": [p["age"] for p in pop],
        "gender": [p["gender"] for p in pop],
        "joined": [days[0] - dt.timedelta(int(tenure0[k])) if joined[k] == 0 else days[joined[k]] for k in range(N)],
        "drift_start": [days[d] if d >= 0 else None for d in drift_start],
        "churned_on": [days[d] if d >= 0 else None for d in churn_day],
        "churn_reason": [r if churn_day[k] >= 0 or drift_start[k] >= 0 else None for k, r in enumerate(reason)],
    })
    t_all = np.concatenate(vis_t)
    c_all = np.concatenate(vis_c)
    visits = pd.DataFrame({
        "date": pd.to_datetime(np.array(days, dtype="datetime64[D]")[t_all]),
        "customer_id": customers.customer_id.to_numpy()[c_all],
        "branch": branches.branch.to_numpy()[br[c_all]],
        "amount": np.round(np.concatenate(vis_amt), 0),
        "items": np.concatenate(vis_items),
        "used_discount": np.concatenate(vis_disc),
        "missed_item": np.concatenate(vis_so),
    })
    return customers, visits


if __name__ == "__main__":
    main()
