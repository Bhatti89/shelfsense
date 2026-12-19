-- Small pre-aggregated tables the API and copilot read (the views scan 2.2M rows each time).
SET search_path TO shelfsense;
DROP TABLE IF EXISTS branch_day, category_day, sku_month;
CREATE TABLE branch_day AS SELECT * FROM v_branch_day;
ALTER TABLE branch_day ADD PRIMARY KEY (branch, date);
CREATE TABLE category_day AS
  SELECT s.date, s.branch, k.category, sum(s.revenue)::real revenue, sum(s.units) units, sum(s.lost_units) lost_units,
         sum(s.demand) demand, sum(s.lost_units * s.price)::real lost_revenue,
         sum(s.waste * s.price * k.unit_cost_ratio)::real waste_cost
  FROM sales_daily s JOIN skus k USING (sku) GROUP BY 1, 2, 3;
ALTER TABLE category_day ADD PRIMARY KEY (branch, category, date);
CREATE INDEX ON category_day (date);
CREATE TABLE sku_month AS
  SELECT date_trunc('month', date)::date AS month, branch, sku, sum(revenue)::real revenue, sum(units) units,
         sum(lost_units) lost_units, sum(demand) demand, sum(lost_units * price)::real lost_revenue,
         count(*) FILTER (WHERE lost_units > 0) stockout_days
  FROM sales_daily GROUP BY 1, 2, 3;
ALTER TABLE sku_month ADD PRIMARY KEY (branch, sku, month);
CREATE INDEX ON sku_month (month);
ANALYZE branch_day; ANALYZE category_day; ANALYZE sku_month;
