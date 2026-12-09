-- Readable categories, fixed segment bands and a fingerprint that groups identical accounts.
-- Codes the UCI documentation does not define (education 0/5/6, marriage 0) are kept and flagged.
CREATE OR REPLACE VIEW clean_accounts AS
SELECT
    s.*,
    CASE s.sex_code WHEN 1 THEN 'male' WHEN 2 THEN 'female' ELSE 'unknown' END AS sex,
    CASE s.education_code
        WHEN 1 THEN 'graduate'
        WHEN 2 THEN 'university'
        WHEN 3 THEN 'high_school'
        ELSE 'other_or_unknown'
    END AS education_group,
    CASE s.marriage_code WHEN 1 THEN 'married' WHEN 2 THEN 'single' WHEN 3 THEN 'other' ELSE 'unknown' END
        AS marriage,
    CASE
        WHEN s.age < 30 THEN '21-29'
        WHEN s.age < 40 THEN '30-39'
        WHEN s.age < 50 THEN '40-49'
        ELSE '50+'
    END AS age_band,
    CASE
        WHEN s.limit_bal <= 50000 THEN 'a: <=50k'
        WHEN s.limit_bal <= 150000 THEN 'b: 50k-150k'
        WHEN s.limit_bal <= 300000 THEN 'c: 150k-300k'
        ELSE 'd: >300k'
    END AS limit_band,
    (s.education_code NOT IN (1, 2, 3, 4)) AS education_undocumented,
    (s.marriage_code NOT IN (1, 2, 3)) AS marriage_undocumented,
    md5(concat_ws(
        '|',
        s.limit_bal, s.sex_code, s.education_code, s.marriage_code, s.age,
        s.pay_sep, s.pay_aug, s.pay_jul, s.pay_jun, s.pay_may, s.pay_apr,
        s.bill_sep, s.bill_aug, s.bill_jul, s.bill_jun, s.bill_may, s.bill_apr,
        s.paid_sep, s.paid_aug, s.paid_jul, s.paid_jun, s.paid_may, s.paid_apr
    )) AS fingerprint
FROM stg_accounts AS s;
