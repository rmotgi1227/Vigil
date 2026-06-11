# Hex dashboard — Vigil family view

Hex is the **surface the judges see**. Connect Hex to the same ClickHouse instance
and build three cells. Keep it clean — this is the "family dashboard," not a SQL IDE.

## Connection
Hex → Data sources → **ClickHouse** → use the `CLICKHOUSE_*` values from `.env`
(host, port 8443, user, password, database `vigil`).

## Cell 1 — Today's routine timeline (the "is she okay?" glance)
```sql
SELECT toStartOfHour(ts) AS hour, location, count() AS activity
FROM vigil.events
WHERE person_id = {{person}} AND toDate(ts) = today()
GROUP BY hour, location ORDER BY hour
```
→ render as a stacked bar / timeline by `location`.

## Cell 2 — This week's sleep vs baseline (trend)
```sql
SELECT day, sum(minutes) AS in_bed_minutes
FROM vigil.activity_daily
WHERE person_id = {{person}} AND activity = 'in_bed' AND day >= today() - 14
GROUP BY day ORDER BY day
```
→ line chart. Add a reference line at the 30-day average.

## Cell 3 — ANOMALY view (the money slide)
```sql
WITH base AS (
    SELECT activity, avg(minutes) AS mu, stddevPop(minutes) AS sd
    FROM vigil.activity_daily
    WHERE person_id = {{person}} AND day >= today() - 30 AND day < today()
    GROUP BY activity
), today_act AS (
    SELECT activity, sum(minutes) AS mins FROM vigil.activity_daily
    WHERE person_id = {{person}} AND day = today() GROUP BY activity
)
SELECT t.activity, round(t.mins,1) today_min, round(b.mu,1) baseline_min,
       round((t.mins-b.mu)/nullIf(b.sd,0),2) AS z
FROM today_act t JOIN base b USING (activity)
ORDER BY abs(z) DESC
```
→ table or bar; highlight rows where `abs(z) > 2` in red. THIS is the slide you
talk over: "bathroom time up, z-score 4 — that's the signal that predicts a hospitalization."

## Cell 4 (optional) — live alert feed
```sql
SELECT ts, person_id, kind, severity, message
FROM vigil.alerts
WHERE person_id = {{person}}
ORDER BY ts DESC
LIMIT 20
```
Table cell. Conditional format: `severity = 'alert'` → red. Populates when fall
demo or anomaly cron fires; empty by default.

## Demo tip
Add a Hex **input parameter** `person` (default = `eleanor`) so every cell is
parameterized and the dashboard looks like a real product, not a query dump.
