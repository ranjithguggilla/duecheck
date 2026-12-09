-- Row-wise model features. Nothing here is fitted on data, so the same SQL runs at training time
-- and on a single scoring request. Anything learned (clipping, scaling, encoding) lives in the
-- scikit-learn pipeline instead.
CREATE OR REPLACE VIEW account_features AS
SELECT
    c.account_id,
    c.limit_bal,
    ln(c.limit_bal) AS log_limit,
    c.age,
    c.education_group,
    greatest(c.pay_sep, 0) AS delay_sep,
    greatest(c.pay_aug, 0) AS delay_aug,
    greatest(c.pay_jul, 0) AS delay_jul,
    greatest(c.pay_jun, 0) AS delay_jun,
    greatest(c.pay_may, 0) AS delay_may,
    greatest(c.pay_apr, 0) AS delay_apr,
    (c.pay_sep >= 1)::INTEGER + (c.pay_aug >= 1)::INTEGER + (c.pay_jul >= 1)::INTEGER
    + (c.pay_jun >= 1)::INTEGER + (c.pay_may >= 1)::INTEGER + (c.pay_apr >= 1)::INTEGER
        AS months_delayed,
    greatest(c.pay_sep, c.pay_aug, c.pay_jul, c.pay_jun, c.pay_may, c.pay_apr, 0) AS max_delay,
    (c.pay_sep = -2)::INTEGER + (c.pay_aug = -2)::INTEGER + (c.pay_jul = -2)::INTEGER
    + (c.pay_jun = -2)::INTEGER + (c.pay_may = -2)::INTEGER + (c.pay_apr = -2)::INTEGER
        AS months_no_use,
    (c.pay_sep = -1)::INTEGER + (c.pay_aug = -1)::INTEGER + (c.pay_jul = -1)::INTEGER
    + (c.pay_jun = -1)::INTEGER + (c.pay_may = -1)::INTEGER + (c.pay_apr = -1)::INTEGER
        AS months_paid_full,
    c.bill_sep / c.limit_bal AS util_sep,
    (c.bill_sep + c.bill_aug + c.bill_jul + c.bill_jun + c.bill_may + c.bill_apr) / 6.0 / c.limit_bal AS util_avg,
    greatest(c.bill_sep, c.bill_aug, c.bill_jul, c.bill_jun, c.bill_may, c.bill_apr) / c.limit_bal AS util_max,
    (c.bill_sep - c.bill_apr) / c.limit_bal AS util_trend,
    -- share of last month's bill paid this month; nothing owed counts as fully paid
    CASE WHEN c.bill_aug <= 0 THEN 1.0 ELSE least(c.paid_sep / c.bill_aug, 2.0) END AS pay_ratio_sep,
    (
        CASE WHEN c.bill_aug <= 0 THEN 1.0 ELSE least(c.paid_sep / c.bill_aug, 2.0) END
        + CASE WHEN c.bill_jul <= 0 THEN 1.0 ELSE least(c.paid_aug / c.bill_jul, 2.0) END
        + CASE WHEN c.bill_jun <= 0 THEN 1.0 ELSE least(c.paid_jul / c.bill_jun, 2.0) END
        + CASE WHEN c.bill_may <= 0 THEN 1.0 ELSE least(c.paid_jun / c.bill_may, 2.0) END
        + CASE WHEN c.bill_apr <= 0 THEN 1.0 ELSE least(c.paid_may / c.bill_apr, 2.0) END
    ) / 5.0 AS pay_ratio_avg,
    (c.paid_sep + c.paid_aug + c.paid_jul + c.paid_jun + c.paid_may + c.paid_apr) / c.limit_bal AS paid_to_limit,
    -- money columns kept for pricing decisions, not used as model inputs
    greatest(c.bill_sep, 0) AS balance,
    greatest((c.bill_sep + c.bill_aug + c.bill_jul + c.bill_jun + c.bill_may + c.bill_apr) / 6.0, 0) AS avg_balance
FROM clean_accounts AS c;
