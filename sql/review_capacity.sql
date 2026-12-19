-- How much additional fraud is found as the team's review capacity grows?
-- Each row in validation_queue is a complete score group. Never split tied scores.
-- Run with python capacity.py. Change the budgets below to try other limits.
WITH budgets(review_limit) AS (VALUES (50), (85), (120), (150), (200)),
ranked AS (
    SELECT b.review_limit, q.alerts, q.tp, q.fp, q.fn, q.threshold,
           ROW_NUMBER() OVER (
               PARTITION BY b.review_limit ORDER BY q.alerts DESC
           ) AS position
      FROM budgets AS b
      JOIN validation_queue AS q ON q.alerts <= b.review_limit
),
chosen AS (
    SELECT review_limit, alerts, tp, fp, fn, threshold
      FROM ranked
     WHERE position = 1
)
SELECT review_limit, alerts, tp AS fraud_found, fp AS false_alerts, fn AS fraud_missed,
       ROUND(100.0 * tp / NULLIF(alerts, 0), 1) AS precision_pct,
       ROUND(100.0 * tp / NULLIF(tp + fn, 0), 1) AS recall_pct,
       alerts - LAG(alerts) OVER w AS additional_reviews,
       tp - LAG(tp) OVER w AS additional_fraud,
       fp - LAG(fp) OVER w AS additional_false_alerts,
       threshold
  FROM chosen
WINDOW w AS (ORDER BY review_limit)
 ORDER BY review_limit;
