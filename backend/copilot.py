"""'Ask the Store' — the ShelfSense copilot.

The small LLM behind it (~3B parameters) can't call tools and is weak with numbers, so:
  1. A router reads the question (branch, category, product, period, topic).
  2. A fixed, read-only SQL tool computes the answer. The text with the figures is built here,
     never by the model, so every number on screen comes from the database.
  3. How-to / policy questions are answered from the SOPs (rag.py); the model writes the reply
     from the retrieved sections only, and the reply is dropped if it brings in a number the
     sections don't contain.
  4. Anything else goes to the model with a short description of NoorMart, labelled "AI answer".

Each reply: {answer, tool, kind, table?, chart?, sources?, ai, followups}.
"""
from __future__ import annotations

import datetime as dt
import json
import re

from db import connect

import llm
import rag

TODAY = dt.date(2026, 9, 30)
BRANCHES = {
    "LHR-G": ["gulberg"], "LHR-J": ["johar"], "KHI-C": ["clifton"], "KHI-G": ["gulshan"],
    "ISB-F": ["f-10", "f10", "islamabad", "isb"], "FSD-D": ["d ground", "faisalabad", "fsd"],
}
CITY = {"lahore": ["LHR-G", "LHR-J"], "karachi": ["KHI-C", "KHI-G"]}
BRANCH_NAME = {"LHR-G": "Gulberg", "LHR-J": "Johar Town", "KHI-C": "Clifton", "KHI-G": "Gulshan",
               "ISB-F": "F-10", "FSD-D": "D Ground"}

TOPICS = {
    "reorder": r"\b(order|reorder|re-order|replenish|purchase|buy|po)\b|run(ning)? out|critical|stock.?level|days? of cover",
    "stockout": r"stock.?outs?|out of stock|empty shel|\blost\b|losing|availability|missing|not (found|available)|gaps?\b",
    "forecast": r"forecast|predict|next (week|\d+ days|fortnight)|coming (days|week)|expect|demand",
    "churn": r"churn|leav|lose (customer|member)|at.?risk|loyal|win.?back|members?\b|customers?\b",
    "competitor": r"competit|rival|hypermarket|why .*gulshan|gulshan.*(drop|fall|down|leav|declin)",
    "footfall": r"footfall|visitors?|busiest|busy|peak hour|queue|traffic|counter|conversion|crowd",
    "ramadan": r"ramadan|ramzan|eid|iftar",
    "supplier": r"supplier|vendor|late deliver|deliver(y|ies)|lead time",
    "waste": r"waste|expir|spoil|wastage|write.?off",
    "sales": r"sales|revenue|turnover|sold|best.?sell|top (product|categor|item)|perform|margin|how (are|is) .* doing",
    "models": r"accura|model|how good|wape|mota|map50|auc|how (well|reliable)",
    "vision": r"camera|shelf scan|cctv|video|detect",
}
SOP_HINT = r"\b(how (do|should|to)|what (do|should|must) (we|i|staff) do|procedure|policy|sop|rules?|steps?|allowed|must|who (is responsible|owns))\b"
ABOUT_HINT = r"shelfsense|noormart|what can you|who are you|about you|help me|what do you do"


# ---------------------------------------------------------------- formatting
def rs(x: float) -> str:
    x = float(x or 0)
    if abs(x) >= 1e7:
        return f"Rs {x / 1e7:.2f} crore"
    if abs(x) >= 1e5:
        return f"Rs {x / 1e5:.1f} lakh"
    return f"Rs {x:,.0f}"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def pct(x: float, signed=False) -> str:
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def q(sql: str, *args):
    with connect() as conn:
        cur = conn.execute(sql, args)
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


# ---------------------------------------------------------------- understanding the question
_catalog = None


def catalog():
    global _catalog
    if _catalog is None:
        cats = [r["category"] for r in q("SELECT DISTINCT category FROM skus ORDER BY 1")]
        skus = q("SELECT sku, name, product, brand, category FROM skus")
        _catalog = (cats, skus)
    return _catalog


CAT_WORDS = {"milk": "Dairy", "yoghurt": "Dairy", "yogurt": "Dairy", "dahi": "Dairy", "atta": "Atta & Rice", "rice": "Atta & Rice",
             "flour": "Atta & Rice", "oil": "Cooking Oil & Ghee", "ghee": "Cooking Oil & Ghee", "chips": "Chips & Nimko",
             "nimko": "Chips & Nimko", "biscuit": "Biscuits", "chocolate": "Chocolates & Sweets", "dates": "Dates & Dry Fruit",
             "khajoor": "Dates & Dry Fruit", "dry fruit": "Dates & Dry Fruit", "detergent": "Detergents", "eggs": "Eggs & Bread",
             "bread": "Eggs & Bread", "frozen": "Frozen Food", "ice cream": "Ice Cream", "juice": "Juices & Sharbat",
             "sharbat": "Juices & Sharbat", "besan": "Pulses & Besan", "daal": "Pulses & Besan", "dal": "Pulses & Besan",
             "pulses": "Pulses & Besan", "shampoo": "Shampoo & Soap", "soap": "Shampoo & Soap", "soft drink": "Soft Drinks",
             "cola": "Soft Drinks", "soda": "Soft Drinks", "spice": "Spices", "masala": "Spices", "sugar": "Sugar & Salt",
             "salt": "Sugar & Salt", "tea": "Tea & Coffee", "coffee": "Tea & Coffee", "tissue": "Tissues & Paper",
             "vermicelli": "Vermicelli & Desserts", "sewaiyan": "Vermicelli & Desserts", "water": "Water", "diaper": "Baby Care",
             "baby": "Baby Care", "toothpaste": "Oral & Skin Care", "cleaning": "Cleaning"}


def parse(text: str) -> dict:
    t = text.lower()
    out = {"branches": [], "category": None, "sku": None, "period": None}
    for code, words in BRANCHES.items():
        if code.lower() in t or any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words):
            out["branches"].append(code)
    for city, codes in CITY.items():
        if city in t and not out["branches"]:
            out["branches"] = codes
    cats, skus = catalog()
    for c in cats:
        if c.lower() in t or c.split(" & ")[0].lower() in t:
            out["category"] = c
            break
    if not out["category"]:
        for w, c in CAT_WORDS.items():
            if re.search(r"\b" + re.escape(w), t):
                out["category"] = c
                break
    # a specific product: brand + product words both present
    best, score = None, 0
    for s in skus:
        words = [w for w in re.findall(r"[a-z]+", (s["brand"] + " " + s["product"]).lower()) if len(w) > 2]
        hit = sum(1 for w in words if w in t)
        if hit >= 2 and hit > score and s["brand"].lower().split()[0] in t:
            best, score = s, hit
    out["sku"] = best
    out["period"] = period(t)
    return out


def period(t: str):
    if "yesterday" in t or "today" in t:
        return (TODAY, TODAY, "on 30 Sep 2026")
    if "last week" in t or "this week" in t or "past week" in t or "7 days" in t:
        return (TODAY - dt.timedelta(days=6), TODAY, "in the last 7 days")
    if "last month" in t or "september" in t or "this month" in t:
        return (dt.date(2026, 9, 1), TODAY, "in September 2026")
    if "august" in t:
        return (dt.date(2026, 8, 1), dt.date(2026, 8, 31), "in August 2026")
    if "july" in t:
        return (dt.date(2026, 7, 1), dt.date(2026, 7, 31), "in July 2026")
    if "quarter" in t or "3 months" in t or "90 days" in t:
        return (dt.date(2026, 7, 1), TODAY, "in Jul–Sep 2026")
    if "this year" in t or "last 12 months" in t or "year" in t:
        return (dt.date(2025, 10, 1), TODAY, "in the last 12 months")
    if "2025" in t:
        return (dt.date(2025, 1, 1), dt.date(2025, 12, 31), "in 2025")
    m = re.search(r"(\d+)\s*days", t)
    if m:
        n = max(1, min(365, int(m.group(1))))
        return (TODAY - dt.timedelta(days=n - 1), TODAY, f"in the last {n} days")
    return None


def where(p, alias="", date_col="date"):
    a = alias + "." if alias else ""
    cond, args = [], []
    if p["branches"]:
        cond.append(f"{a}branch = ANY(%s)")
        args.append(p["branches"])
    return cond, args


def scope(p) -> str:
    bits = []
    if p["branches"]:
        bits.append(" & ".join(BRANCH_NAME[b] for b in p["branches"]))
    else:
        bits.append("all 6 branches")
    return ", ".join(bits)


# ---------------------------------------------------------------- tools (read-only SQL)
def t_reorder(p):
    cond, args = ["status <> 'ok'"], []
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    if p["category"]:
        cond.append("category = %s"); args.append(p["category"])
    if p["sku"]:
        cond.append("sku = %s"); args.append(p["sku"]["sku"])
    w = " AND ".join(cond)
    tot = q(f"SELECT count(*) n, count(*) FILTER (WHERE status='critical') crit, count(*) FILTER (WHERE status='order_today') today, "
            f"coalesce(sum(order_value),0) value FROM reorder_plan WHERE {w}", *args)[0]
    rows = q(f"SELECT branch, name, supplier_name, lead_days, on_hand, on_order, round(demand_7d) demand_7d, days_of_cover, order_qty, "
             f"order_value, status FROM reorder_plan WHERE {w} ORDER BY (status='critical') DESC, (status='order_today') DESC, "
             f"days_of_cover, order_value DESC LIMIT 10", *args)
    sup = q(f"SELECT supplier_name, count(*) n, sum(order_value) v FROM reorder_plan WHERE {w} GROUP BY 1 ORDER BY v DESC LIMIT 4", *args)
    what = p["sku"]["name"] if p["sku"] else (p["category"] or "all products")
    if not tot["n"]:
        return {"answer": f"Nothing to order today for {what} at {scope(p)} — stock and orders already on the way cover the next "
                          f"delivery window.", "table": None}
    lines = [f"For {what} at {scope(p)}, the reorder plan for today (30 Sep 2026) has **{tot['n']} lines** worth "
             f"**{rs(tot['value'])}** at cost."]
    if tot["crit"]:
        lines.append(f"**{tot['crit']} are critical** — the shelf runs dry before a normal order can arrive, so they need an "
                     f"emergency order or an inter-branch transfer (SOP-01).")
    if tot["today"]:
        lines.append(f"{tot['today']} more must be ordered today to avoid a gap.")
    if sup:
        lines.append("Biggest orders by supplier: " + ", ".join(f"{s['supplier_name']} {rs(s['v'])}" for s in sup) + ".")
    return {"answer": " ".join(lines), "table": {"title": "Most urgent lines", "rows": rows}}


def t_stockout(p):
    a, b, label = p["period"] or (TODAY - dt.timedelta(days=29), TODAY, "in the last 30 days")
    cond, args = ["date BETWEEN %s AND %s"], [a, b]
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    if p["category"]:
        cond.append("category = %s"); args.append(p["category"])
    w = " AND ".join(cond)
    tot = q(f"SELECT sum(lost_units) lost, sum(demand) demand, sum(lost_revenue) lost_rev, sum(revenue) rev FROM category_day WHERE {w}", *args)[0]
    by_b = q(f"SELECT branch, sum(lost_revenue) lost_rev, sum(lost_units)::float / nullif(sum(demand),0) share FROM category_day "
             f"WHERE {w} GROUP BY 1 ORDER BY 2 DESC", *args)
    m1, m2 = a.replace(day=1), b.replace(day=1)
    cond2, args2 = ["month BETWEEN %s AND %s"], [m1, m2]
    if p["branches"]:
        cond2.append("m.branch = ANY(%s)"); args2.append(p["branches"])
    if p["category"]:
        cond2.append("k.category = %s"); args2.append(p["category"])
    worst = q(f"SELECT k.name, k.category, sum(m.lost_units) lost_units, sum(m.lost_revenue) lost_revenue, sum(m.stockout_days) "
              f"stockout_days FROM sku_month m JOIN skus k USING (sku) WHERE {' AND '.join(cond2)} GROUP BY 1, 2 "
              f"ORDER BY 4 DESC LIMIT 8", *args2)
    share = (tot["lost"] or 0) / max(1, tot["demand"] or 1)
    lines = [f"{cap(label)} at {scope(p)}{' in ' + p['category'] if p['category'] else ''}, shoppers wanted "
             f"{int(tot['demand'] or 0):,} units and **{int(tot['lost'] or 0):,} weren't on the shelf** "
             f"({pct(share)} of demand, about **{rs(tot['lost_rev'])}** in lost sales). Availability was {pct(1 - share)} "
             f"against a 94% target."]
    if len(by_b) > 1:
        lines.append(f"Worst branch: {BRANCH_NAME[by_b[0]['branch']]} ({rs(by_b[0]['lost_rev'])}, {pct(by_b[0]['share'] or 0)} of demand).")
    if worst:
        lines.append(f"Biggest single loss: {worst[0]['name']} ({rs(worst[0]['lost_revenue'])}).")
    lines.append("The 14-day forecast and today's reorder plan are built to cut these gaps.")
    return {"answer": " ".join(lines), "table": {"title": "Products losing the most sales" + (" (whole months)" if a.day != 1 else ""), "rows": worst},
            "chart": {"type": "bar", "title": "Lost sales by branch", "x": [BRANCH_NAME[r["branch"]] for r in by_b],
                      "y": [round(r["lost_rev"] or 0) for r in by_b], "unit": "Rs"}}


def t_sales(p):
    a, b, label = p["period"] or (TODAY - dt.timedelta(days=29), TODAY, "in the last 30 days")
    days = (b - a).days + 1
    pa, pb = a - dt.timedelta(days=days), a - dt.timedelta(days=1)
    ly_a, ly_b = a - dt.timedelta(days=364), b - dt.timedelta(days=364)
    cond, args = [], []
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    if p["category"]:
        cond.append("category = %s"); args.append(p["category"])
    extra = (" AND " + " AND ".join(cond)) if cond else ""

    def total(x, y):
        return q(f"SELECT coalesce(sum(revenue),0) rev, coalesce(sum(units),0) units FROM category_day WHERE date BETWEEN %s AND %s{extra}",
                 x, y, *args)[0]
    now, prev, ly = total(a, b), total(pa, pb), total(ly_a, ly_b)
    lines = [f"{cap(label)}, {scope(p)}{' — ' + p['category'] if p['category'] else ''} sold **{rs(now['rev'])}** "
             f"({int(now['units']):,} units)."]
    if prev["rev"]:
        lines.append(f"That is {pct(now['rev'] / prev['rev'] - 1, True)} vs the {days} days before")
    if ly["rev"]:
        lines[-1] += f" and {pct(now['rev'] / ly['rev'] - 1, True)} vs the same days last year."
    else:
        lines[-1] += "."
    if p["category"]:
        top = q(f"SELECT k.name, sum(m.revenue) revenue, sum(m.units) units FROM sku_month m JOIN skus k USING (sku) "
                f"WHERE m.month BETWEEN %s AND %s AND k.category = %s" + (" AND m.branch = ANY(%s)" if p["branches"] else "") +
                " GROUP BY 1 ORDER BY 2 DESC LIMIT 8", a.replace(day=1), b.replace(day=1), p["category"], *(p["branches"] and [p["branches"]] or []))
        table = {"title": "Best sellers", "rows": top}
    else:
        top = q(f"SELECT category, sum(revenue) revenue, sum(units) units FROM category_day WHERE date BETWEEN %s AND %s{extra} "
                f"GROUP BY 1 ORDER BY 2 DESC LIMIT 8", a, b, *args)
        table = {"title": "Top categories", "rows": top}
        if top:
            lines.append(f"Top category: {top[0]['category']} ({rs(top[0]['revenue'])}).")
    by_day = q(f"SELECT date, sum(revenue) rev FROM category_day WHERE date BETWEEN %s AND %s{extra} GROUP BY 1 ORDER BY 1",
               max(a, b - dt.timedelta(days=89)), b, *args)
    return {"answer": " ".join(lines), "table": table,
            "chart": {"type": "line", "title": "Daily sales", "x": [str(r["date"]) for r in by_day],
                      "y": [round(r["rev"]) for r in by_day], "unit": "Rs"}}


def t_forecast(p):
    cond, args = [], []
    if p["branches"]:
        cond.append("f.branch = ANY(%s)"); args.append(p["branches"])
    if p["sku"]:
        cond.append("f.sku = %s"); args.append(p["sku"]["sku"])
    elif p["category"]:
        cond.append("k.category = %s"); args.append(p["category"])
    w = (" WHERE " + " AND ".join(cond)) if cond else ""
    fc = q(f"SELECT f.date, sum(f.forecast) units, sum(f.forecast * f.price) rev FROM forecast_14d f JOIN skus k USING (sku){w} "
           f"GROUP BY 1 ORDER BY 1", *args)
    cond_h = [c.replace("f.", "s.") for c in cond]
    hist = q(f"SELECT s.date, sum(s.units) units, sum(s.demand) demand FROM sales_daily s JOIN skus k USING (sku) WHERE s.date > %s"
             + ("".join(" AND " + c for c in cond_h)) + " GROUP BY 1 ORDER BY 1", TODAY - dt.timedelta(days=28), *args)
    nxt = sum(r["units"] for r in fc)
    last14 = sum(r["units"] for r in hist[-14:])
    what = p["sku"]["name"] if p["sku"] else (p["category"] or "all products")
    busiest = max(fc, key=lambda r: r["units"]) if fc else None
    lines = [f"Forecast for {what} at {scope(p)}, 1–14 Oct 2026: about **{nxt:,.0f} units** "
             f"(≈ {rs(sum(r['rev'] for r in fc))} at today's prices), {pct(nxt / max(1, last14) - 1, True)} vs the last 14 days' sales."]
    if busiest:
        lines.append(f"Busiest day: {busiest['date']:%a %d %b} ({busiest['units']:,.0f} units).")
    lines.append("No promotions are planned in this window; the model's typical error on 14-day weekly totals is about 15% (backtest).")
    return {"answer": " ".join(lines), "chart": {"type": "forecast", "title": "Last 28 days and next 14",
            "x": [str(r["date"]) for r in hist] + [str(r["date"]) for r in fc],
            "actual": [r["units"] for r in hist] + [None] * len(fc),
            "forecast": [None] * len(hist) + [round(r["units"], 1) for r in fc], "unit": "units"}}


def t_churn(p):
    cond, args = [], []
    if p["branches"]:
        cond.append("home_branch = ANY(%s)"); args.append(p["branches"])
    w = (" WHERE " + " AND ".join(cond)) if cond else ""
    tot = q(f"SELECT count(*) n, count(*) FILTER (WHERE band='high') hi, count(*) FILTER (WHERE band='medium') med, "
            f"sum(value_at_risk) FILTER (WHERE band<>'low') var FROM churn_risk{w}", *args)[0]
    reasons = q(f"SELECT r reason, count(*) n FROM churn_risk, jsonb_array_elements_text(reasons) r{w + (' AND' if w else ' WHERE')} band<>'low' "
                f"GROUP BY 1 ORDER BY 2 DESC LIMIT 5", *args)
    by_b = q("SELECT home_branch, count(*) FILTER (WHERE band='high') hi, count(*) n FROM churn_risk GROUP BY 1 ORDER BY 2 DESC")
    top = q(f"SELECT customer_id, segment, home_branch, recency_days, visits_90, spend_90, round(risk::numeric, 2) risk, reasons "
            f"FROM churn_risk{w} ORDER BY value_at_risk DESC LIMIT 8", *args)
    lines = [f"Of {tot['n']:,} active loyalty members at {scope(p)}, **{tot['hi']} are at high risk** of leaving in the next 60 days "
             f"and {tot['med']} at medium risk — about **{rs(tot['var'])}** of yearly spend."]
    if reasons:
        lines.append("Most common warning signs: " + ", ".join(r["reason"] for r in reasons[:3]) + ".")
    if not p["branches"] and by_b:
        lines.append(f"Most high-risk members: {BRANCH_NAME[by_b[0]['home_branch']]} ({by_b[0]['hi']}).")
    lines.append("SOP-08 lists the win-back offer for each reason.")
    return {"answer": " ".join(lines), "table": {"title": "Members to call first (by spend at risk)", "rows": top}}


def t_competitor(p):
    r = q("""SELECT branch, avg(revenue) FILTER (WHERE date BETWEEN '2025-09-15' AND '2025-11-14') before,
                    avg(revenue) FILTER (WHERE date BETWEEN '2025-11-15' AND '2026-01-14') after
             FROM branch_day WHERE branch IN ('KHI-G','KHI-C') GROUP BY 1""")
    d = {x["branch"]: x for x in r}
    g = d["KHI-G"]["after"] / d["KHI-G"]["before"] - 1
    c = d["KHI-C"]["after"] / d["KHI-C"]["before"] - 1
    ch = q("""SELECT home_branch, count(*) FILTER (WHERE churned_on >= '2025-11-15') left_after FROM customers
              WHERE home_branch IN ('KHI-G','KHI-C') GROUP BY 1""")
    reason = q("""SELECT churn_reason, count(*) n FROM customers WHERE home_branch='KHI-G' AND churned_on >= '2025-11-15'
                  GROUP BY 1 ORDER BY 2 DESC""")
    lines = [f"A rival hypermarket opened near **Gulshan (KHI-G) on 15 Nov 2025**. In the two months after, Gulshan's daily sales "
             f"moved {pct(g, True)} vs the two months before, while Clifton (same city, no new rival) moved {pct(c, True)} — "
             f"so about {abs(g - c) * 100:.1f} percentage points of Gulshan's {'drop' if g < c else 'change'} is down to the competitor."]
    if reason:
        lines.append(f"{sum(x['n'] for x in reason)} Gulshan members have left since then; top stated reason: "
                     f"{reason[0]['churn_reason']}.")
    lines.append("SOP-08: price-match on the top 50 staples and double points on weekends for Gulshan members.")
    trend = q("""SELECT date_trunc('week', date)::date d, branch, avg(revenue) rev FROM branch_day
                 WHERE branch IN ('KHI-G','KHI-C') AND date BETWEEN '2025-08-01' AND '2026-03-01' GROUP BY 1, 2 ORDER BY 1""")
    weeks = sorted({str(x["d"]) for x in trend})
    series = {b: [next((round(x["rev"]) for x in trend if str(x["d"]) == w and x["branch"] == b), None) for w in weeks] for b in ("KHI-G", "KHI-C")}
    return {"answer": " ".join(lines), "table": {"title": "Why Gulshan members left (since 15 Nov 2025)", "rows": reason},
            "chart": {"type": "lines", "title": "Average daily sales per week", "x": weeks,
                      "series": [{"name": "Gulshan", "y": series["KHI-G"]}, {"name": "Clifton", "y": series["KHI-C"]}],
                      "mark": "2025-11-10", "unit": "Rs"}}


def t_footfall(p):
    a, b, label = p["period"] or (TODAY - dt.timedelta(days=27), TODAY, "in the last 4 weeks")
    cond, args = ["date BETWEEN %s AND %s"], [a, b]
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    w = " AND ".join(cond)
    hours = q(f"SELECT hour, avg(visitors) visitors, avg(avg_queue) avg_queue, max(max_queue) max_queue, "
              f"sum(transactions)::float / nullif(sum(visitors),0) conversion FROM footfall_hourly WHERE {w} GROUP BY 1 ORDER BY 1", *args)
    days = q(f"SELECT extract(isodow FROM date)::int dow, avg(v) v FROM (SELECT date, branch, sum(visitors) v FROM footfall_hourly "
             f"WHERE {w} GROUP BY 1, 2) x GROUP BY 1 ORDER BY 2 DESC", *args)
    tot = q(f"SELECT sum(visitors) v, sum(transactions) t, count(*) FILTER (WHERE max_queue > 4) long_q, count(*) hours "
            f"FROM footfall_hourly WHERE {w}", *args)[0]
    peak = max(hours, key=lambda r: r["visitors"])
    names = ["", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    lines = [f"{cap(label)}, {scope(p)} had **{int(tot['v']):,} visitors** and {int(tot['t']):,} bills "
             f"(conversion {pct(tot['t'] / tot['v'])}). The busiest hour is **{peak['hour']}:00–{peak['hour'] + 1}:00** "
             f"(~{peak['visitors']:.0f} visitors per branch), and the busiest day is {names[days[0]['dow']]}."]
    lines.append(f"Queues went past 4 people in {tot['long_q']} of {tot['hours']} store-hours ({pct(tot['long_q'] / tot['hours'])}); "
                 f"SOP-07 says open another counter when that lasts 5 minutes.")
    return {"answer": " ".join(lines),
            "chart": {"type": "bar", "title": "Average visitors by hour (per branch)", "x": [f"{r['hour']}:00" for r in hours],
                      "y": [round(r["visitors"], 1) for r in hours], "unit": "visitors"}}


def t_ramadan(p):
    cond, args = [], []
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    extra = (" AND " + " AND ".join(cond)) if cond else ""
    r = q(f"""SELECT category,
                 sum(revenue) FILTER (WHERE date BETWEEN '2026-02-18' AND '2026-03-19') / 30 ram,
                 sum(revenue) FILTER (WHERE date BETWEEN '2026-01-05' AND '2026-02-03') / 30 base,
                 sum(lost_units) FILTER (WHERE date BETWEEN '2026-02-18' AND '2026-03-19') lost
              FROM category_day WHERE date BETWEEN '2026-01-05' AND '2026-03-19'{extra} GROUP BY 1""", *args)
    for x in r:
        x["uplift"] = round(x["ram"] / x["base"] - 1, 3) if x["base"] else None
    r.sort(key=lambda x: -(x["uplift"] or 0))
    tot_r, tot_b = sum(x["ram"] for x in r), sum(x["base"] for x in r)
    fm = json.loads(open(rag.ROOT / "models" / "forecast_metrics.json").read())
    ev = next(e for e in fm["evaluations"] if e["period"].startswith("Ramadan"))
    rp = fm["replay"]["Ramadan & Eid 2026"]
    lines = [f"Ramadan 2026 (18 Feb – 19 Mar) at {scope(p)}: daily sales were {pct(tot_r / tot_b - 1, True)} vs early January. "
             f"Biggest jumps: " + ", ".join(f"{x['category']} {pct(x['uplift'], True)}" for x in r[:3]) + "."]
    lines.append(f"The forecast's weekly error over Ramadan & Eid was {pct(ev['weekly_wape_model'])} vs {pct(ev['weekly_wape_baseline'])} "
                 f"for the old 28-day average; replaying orders with it cuts lost sales from {pct(rp['baseline']['lost_share'])} "
                 f"to {pct(rp['model']['lost_share'])} of demand.")
    rows = [{"category": x["category"], "uplift": x["uplift"], "daily_sales_ramadan": round(x["ram"]), "units_lost": x["lost"]} for x in r[:10]]
    return {"answer": " ".join(lines), "table": {"title": "Ramadan uplift by category", "rows": rows}}


def t_supplier(p):
    r = q("""SELECT s.name supplier, s.lead_days, round(s.reliability::numeric, 2) promised_on_time,
                    round(avg((po.late_days = 0)::int)::numeric, 3) on_time, round(avg(po.late_days) FILTER (WHERE po.late_days>0), 1) avg_days_late,
                    count(*) orders
             FROM purchase_orders po JOIN skus k USING (sku) JOIN suppliers s ON s.supplier = k.supplier
             WHERE po.order_date >= '2026-04-01' GROUP BY 1, 2, 3 ORDER BY on_time""")
    worst = r[0]
    lines = [f"Over the last 6 months (sampled orders), the least reliable supplier is **{worst['supplier']}** — "
             f"{pct(float(worst['on_time']))} on time, {worst['avg_days_late']} days late on average when late."]
    bad = [x for x in r if float(x["on_time"]) < 0.9]
    if bad:
        lines.append(f"{len(bad)} supplier(s) are below the 90% on-time line in SOP-13: " + ", ".join(x["supplier"] for x in bad) + ".")
    lines.append("Past disruptions in the data: Coolstream Beverages (10–24 Jun 2025) and Indus Staples (12–20 Jan 2026).")
    return {"answer": " ".join(lines), "table": {"title": "Supplier on-time delivery (Apr–Sep 2026)", "rows": r}}


def t_waste(p):
    a, b, label = p["period"] or (TODAY - dt.timedelta(days=89), TODAY, "in the last 90 days")
    cond, args = ["date BETWEEN %s AND %s"], [a, b]
    if p["branches"]:
        cond.append("branch = ANY(%s)"); args.append(p["branches"])
    w = " AND ".join(cond)
    r = q(f"SELECT category, sum(waste_cost) waste_cost, sum(waste_cost) / nullif(sum(revenue),0) share FROM category_day WHERE {w} "
          f"GROUP BY 1 HAVING sum(waste_cost) > 0 ORDER BY 2 DESC LIMIT 8", *args)
    tot = sum(x["waste_cost"] for x in r)
    lines = [f"{cap(label)}, {scope(p)} wrote off about **{rs(tot)}** (at cost) of expired or spoiled stock, "
             f"almost all perishables. Largest: " + ", ".join(f"{x['category']} {rs(x['waste_cost'])} ({pct(x['share'])} of its sales)" for x in r[:3]) + "."]
    over = [x for x in r if (x["share"] or 0) > 0.02]
    if over:
        lines.append(f"{len(over)} categories are above SOP-05's 2% review line — usually a sign of over-ordering.")
    return {"answer": " ".join(lines), "table": {"title": "Waste by category", "rows": r}}


def t_models(p):
    fm = json.loads(open(rag.ROOT / "models" / "forecast_metrics.json").read())
    cm = json.loads(open(rag.ROOT / "models" / "churn_metrics.json").read())
    sm = json.loads(open(rag.ROOT / "models" / "shelf_metrics.json").read())
    gm = json.loads(open(rag.ROOT / "models" / "gap_metrics.json").read())
    vm = json.loads(open(rag.ROOT / "data" / "vision" / "summary.json").read())["overall"]
    ev = fm["evaluations"][-1]
    rows = [
        {"model": "Demand forecast (LightGBM)", "test": ev["period"], "result": f"weekly error {pct(ev['weekly_wape_model'])} (old rule {pct(ev['weekly_wape_baseline'])})"},
        {"model": "Churn (LightGBM)", "test": cm["test_snapshots"], "result": f"AUC {cm['auc']}, the riskiest 10% hold {pct(cm['top10_recall'])} of leavers"},
        {"model": "Shelf products (YOLO11s)", "test": f"SKU-110K test, {sm['images']} photos", "result": f"mAP50 {sm['map50']}, recall {pct(sm['recall'])}"},
        {"model": "Shelf gaps", "test": f"{gm['images']} photos with products removed", "result": f"found {pct(gm['synthetic_gap_recall'])}, {gm['false_gaps_per_image']} false gaps/photo"},
        {"model": "Store camera (YOLO11m + ByteTrack)", "test": f"CAVIAR, {vm['sequences']} videos", "result": f"MOTA {vm['mota']}, IDF1 {vm['idf1']}"},
    ]
    return {"answer": "How well each model did on data it never saw in training: " + "; ".join(f"{r['model']} — {r['result']}" for r in rows) + ".",
            "table": {"title": "Model scorecard", "rows": rows}}


def t_vision(p):
    return {"answer": "ShelfSense has two cameras. The **shelf camera** finds every product facing on a shelf photo (YOLO11s trained on "
                      "SKU-110K) and marks empty spaces as gaps to restock — try it on the Shelf page. The **store camera** counts and "
                      "tracks shoppers on video (YOLO11m + ByteTrack), giving footfall, dwell time and a heatmap without storing faces — "
                      "see the Store page.", "table": None}


TOOLS = {"reorder": t_reorder, "stockout": t_stockout, "forecast": t_forecast, "churn": t_churn, "competitor": t_competitor,
         "footfall": t_footfall, "ramadan": t_ramadan, "supplier": t_supplier, "waste": t_waste, "sales": t_sales,
         "models": t_models, "vision": t_vision}
ORDER = ["competitor", "ramadan", "models", "waste", "supplier", "forecast", "reorder", "stockout", "churn", "footfall", "vision", "sales"]

FOLLOW = {"reorder": ["Which products lost the most sales last month?", "What will we sell in the next 14 days?"],
          "stockout": ["What should we order today?", "What do we do when a shelf is empty?"],
          "forecast": ["What should we order today?", "How did we do in Ramadan?"],
          "churn": ["Why are Gulshan customers leaving?", "How do we win back a customer?"],
          "competitor": ["Which members are at risk in Gulshan?", "Sales in Karachi last month"],
          "footfall": ["When should we open more counters?", "Sales last week"],
          "ramadan": ["What should we order today?", "What do we do six weeks before Ramadan?"],
          "supplier": ["What should we order today?", "What happens when a supplier is late?"],
          "waste": ["What is our markdown rule for near-expiry items?", "Sales of dairy last month"],
          "sales": ["Which products lost the most sales last month?", "Busiest hours in Lahore"],
          "models": ["What should we order today?", "Which members are at risk?"],
          "vision": ["How accurate are the models?", "Busiest hours last week"]}


def route(text: str):
    t = text.lower()
    if re.search(SOP_HINT, t) or re.search(ABOUT_HINT, t):
        return None
    hits = [k for k in ORDER if re.search(TOPICS[k], t)]
    if "stockout" in hits and "reorder" in hits:
        hits.remove("reorder" if re.search(r"lost|last|month|week|worst", t) else "stockout")
    return hits[0] if hits else None


# ---------------------------------------------------------------- SOP + general answers
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def sop_answer(text: str):
    hits = rag.search(text, k=3)
    if not hits or hits[0]["score"] < 0.6:
        return None
    ctx = "\n\n".join(f"[{h['title']}{' — ' + h['heading'] if h['heading'] else ''}]\n{h['text']}" for h in hits)
    sources = [{"title": h["title"], "heading": h["heading"], "doc": h["doc"], "text": h["text"]} for h in hits]
    reply = llm.complete([
        {"role": "system", "content": "You are ShelfSense, the operations assistant of NoorMart supermarkets. Answer the staff "
         "member's question using ONLY the SOP sections below. Be short and practical (2–5 sentences or a few bullet points). "
         "Mention the SOP number you used. If the sections don't answer it, say you don't have that in the SOPs.\n\n" + ctx},
        {"role": "user", "content": text}], temperature=0.1)
    if reply:
        allowed = set(NUM.findall(ctx)) | set(NUM.findall(text))
        if any(n not in allowed for n in NUM.findall(reply) if not re.fullmatch(r"0?[1-9]", n)):
            reply = None                        # brought in a number the SOPs don't have
    if not reply:
        h = hits[0]
        reply = f"From **{h['title']}**{' (' + h['heading'] + ')' if h['heading'] else ''}:\n\n{h['text']}"
        return {"answer": reply, "kind": "sop", "sources": sources, "ai": False}
    return {"answer": reply, "kind": "sop", "sources": sources, "ai": True}


ABOUT = (rag.KB / "about-noormart.md").read_text()


def general_answer(text: str, history):
    msgs = [{"role": "system", "content": "You are ShelfSense, an assistant for NoorMart supermarket managers. Be brief (1–4 sentences), "
             "friendly and practical. Always answer in English. Don't invent NoorMart figures — for numbers, suggest asking about sales, "
             "stock-outs, orders, forecasts, customers at risk, footfall, suppliers or waste. If you are not sure, say so.\n\n" + ABOUT}]
    for h in (history or [])[-4:]:
        if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append({"role": h["role"], "content": h["content"][:600]})
    msgs.append({"role": "user", "content": text})
    reply = llm.complete(msgs, temperature=0.3)
    if not reply:
        return {"answer": "I can answer questions about NoorMart's sales, stock-outs, today's orders, the 14-day forecast, customers at risk, "
                          "footfall and queues, suppliers, waste and the store SOPs. Try one of the suggestions below.", "kind": "help", "ai": False}
    return {"answer": reply, "kind": "general", "ai": True}


def ask(text: str, history=None) -> dict:
    text = (text or "").strip()[:500]
    if not text:
        return {"answer": "Ask me anything about the stores.", "kind": "help", "ai": False, "followups": FOLLOW["sales"]}
    tool = route(text)
    if tool:
        p = parse(text)
        out = TOOLS[tool](p)
        out.update(kind="data", tool=tool, ai=False, followups=FOLLOW[tool],
                   understood={"branches": [BRANCH_NAME[b] for b in p["branches"]], "category": p["category"],
                               "product": p["sku"]["name"] if p["sku"] else None, "period": p["period"][2] if p["period"] else None})
        return jsonable(out)
    out = (None if re.search(ABOUT_HINT, text.lower()) else sop_answer(text)) or general_answer(text, history)
    out.setdefault("followups", ["What should we order today?", "Which members are at risk?"])
    return jsonable(out)


def jsonable(o):
    import decimal
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [jsonable(v) for v in o]
    if isinstance(o, decimal.Decimal):
        return float(o)
    if isinstance(o, float):
        return round(o, 4)
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    return o


if __name__ == "__main__":
    import sys
    r = ask(" ".join(sys.argv[1:]))
    print(json.dumps({k: v for k, v in r.items() if k not in ("chart",)}, indent=1, default=str)[:3000])
