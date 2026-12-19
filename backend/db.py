"""PostgreSQL helpers and the loader that puts the simulated data into schema `shelfsense`.

Database: a local PostgreSQL database over the unix socket (peer auth).
Load:  python db.py load      (single core, low priority — run via systemd-run)
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

DSN = os.environ.get("SHELFSENSE_DSN", "postgresql:///shelfsense?host=/var/run/postgresql")
SCHEMA = "shelfsense"
DATA = Path(__file__).resolve().parent.parent / "data"


def connect(**kw):
    conn = psycopg.connect(DSN, **kw)
    conn.execute(f"SET search_path TO {SCHEMA}, public")
    return conn


DDL = f"""
CREATE SCHEMA IF NOT EXISTS {SCHEMA};
SET search_path TO {SCHEMA};

DROP TABLE IF EXISTS sales_daily, footfall_hourly, visits, customers, promotions, purchase_orders,
  weather, calendar, skus, branches, suppliers CASCADE;

CREATE TABLE branches (branch text PRIMARY KEY, name text NOT NULL, city text NOT NULL, size real NOT NULL);
CREATE TABLE suppliers (supplier text PRIMARY KEY, name text NOT NULL, lead_days int NOT NULL, reliability real NOT NULL);
CREATE TABLE skus (
  sku text PRIMARY KEY, name text NOT NULL, brand text NOT NULL, product text NOT NULL, size text NOT NULL,
  category text NOT NULL, supplier text NOT NULL REFERENCES suppliers, aisle int NOT NULL,
  shelf_life_days int NOT NULL, base_price real NOT NULL, unit_cost_ratio real NOT NULL,
  popularity real NOT NULL, house_brand boolean NOT NULL);
CREATE TABLE calendar (
  date date PRIMARY KEY, dow int, dom int, month int, ramadan boolean, pre_eid_fitr real, pre_eid_adha real,
  eid_holiday boolean, sale_event text);
CREATE TABLE weather (date date, city text, temp_c real, PRIMARY KEY (date, city));
CREATE TABLE promotions (sku text REFERENCES skus, start date, "end" date, discount real);
CREATE TABLE purchase_orders (order_date date, branch text REFERENCES branches, sku text REFERENCES skus,
  qty int, arrival_date date, late_days int);
CREATE TABLE sales_daily (
  date date NOT NULL, branch text NOT NULL REFERENCES branches, sku text NOT NULL REFERENCES skus,
  units int NOT NULL, demand int NOT NULL, lost_units int NOT NULL, price real NOT NULL, promo real NOT NULL,
  stock_close int NOT NULL, received int NOT NULL, waste int NOT NULL, revenue real NOT NULL, temp_c real,
  PRIMARY KEY (branch, sku, date));
CREATE TABLE footfall_hourly (date date, branch text REFERENCES branches, hour int, visitors int, transactions int,
  counters_open int, avg_queue real, max_queue int, PRIMARY KEY (branch, date, hour));
CREATE TABLE customers (customer_id text PRIMARY KEY, segment text, home_branch text REFERENCES branches, age int,
  gender text, joined date, drift_start date, churned_on date, churn_reason text);
CREATE TABLE visits (date date, customer_id text REFERENCES customers, branch text REFERENCES branches,
  amount real, items int, used_discount boolean, missed_item boolean);
"""

INDEXES = f"""
SET search_path TO {SCHEMA};
CREATE INDEX ON sales_daily (date);
CREATE INDEX ON sales_daily (date, branch);
CREATE INDEX ON visits (customer_id, date);
CREATE INDEX ON visits (date);
CREATE INDEX ON promotions (sku);
CREATE INDEX ON customers (home_branch);
"""

# Handy views the API, dashboards and the copilot share, so every screen
# computes the same numbers the same way.
VIEWS = f"""
SET search_path TO {SCHEMA};
CREATE OR REPLACE VIEW v_branch_day AS
  SELECT s.date, s.branch, sum(s.revenue) AS revenue, sum(s.units) AS units, sum(s.demand) AS demand,
         sum(s.lost_units) AS lost_units, sum(s.lost_units * s.price) AS lost_revenue,
         sum(s.waste * s.price * k.unit_cost_ratio) AS waste_cost,
         sum(s.revenue * (1 - k.unit_cost_ratio)) AS gross_margin
  FROM sales_daily s JOIN skus k USING (sku) GROUP BY s.date, s.branch;
CREATE OR REPLACE VIEW v_category_day AS
  SELECT s.date, s.branch, k.category, sum(s.revenue) AS revenue, sum(s.units) AS units,
         sum(s.lost_units) AS lost_units, sum(s.demand) AS demand
  FROM sales_daily s JOIN skus k USING (sku) GROUP BY s.date, s.branch, k.category;
"""


def copy_df(conn, table, df: pd.DataFrame):
    cols = ", ".join(f'"{c}"' for c in df.columns)
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
            while chunk := buf.read(1 << 20):
                cp.write(chunk)
    print(f"  {table}: {len(df):,} rows", flush=True)


def load():
    with connect() as conn:
        conn.execute(DDL)
        order = ["branches", "suppliers", "skus", "calendar", "weather", "promotions", "customers"]
        for name in order:
            copy_df(conn, name, pd.read_parquet(DATA / f"{name}.parquet"))
        copy_df(conn, "purchase_orders", pd.read_parquet(DATA / "purchase_orders_sample.parquet"))
        copy_df(conn, "footfall_hourly", pd.read_parquet(DATA / "footfall_hourly.parquet"))
        # big tables in slices so memory stays small
        for name in ["sales_daily", "visits"]:
            df = pd.read_parquet(DATA / f"{name}.parquet")
            for i in range(0, len(df), 500_000):
                copy_df(conn, name, df.iloc[i:i + 500_000])
            del df
        conn.execute(INDEXES)
        conn.execute(VIEWS)
        conn.execute(f"ANALYZE")
        conn.commit()
    print("loaded")


if __name__ == "__main__":
    if sys.argv[1:] == ["load"]:
        load()
    else:
        print(__doc__)
