-- Typed, renamed view over the raw workbook table. Month suffixes follow the source:
-- PAY_0 / BILL_AMT1 / PAY_AMT1 are September 2005, PAY_6 / BILL_AMT6 / PAY_AMT6 are April 2005.
CREATE OR REPLACE VIEW stg_accounts AS
SELECT
    CAST("ID" AS INTEGER) AS account_id,
    CAST("LIMIT_BAL" AS DOUBLE) AS limit_bal,
    CAST("SEX" AS INTEGER) AS sex_code,
    CAST("EDUCATION" AS INTEGER) AS education_code,
    CAST("MARRIAGE" AS INTEGER) AS marriage_code,
    CAST("AGE" AS INTEGER) AS age,
    CAST("PAY_0" AS INTEGER) AS pay_sep,
    CAST("PAY_2" AS INTEGER) AS pay_aug,
    CAST("PAY_3" AS INTEGER) AS pay_jul,
    CAST("PAY_4" AS INTEGER) AS pay_jun,
    CAST("PAY_5" AS INTEGER) AS pay_may,
    CAST("PAY_6" AS INTEGER) AS pay_apr,
    CAST("BILL_AMT1" AS DOUBLE) AS bill_sep,
    CAST("BILL_AMT2" AS DOUBLE) AS bill_aug,
    CAST("BILL_AMT3" AS DOUBLE) AS bill_jul,
    CAST("BILL_AMT4" AS DOUBLE) AS bill_jun,
    CAST("BILL_AMT5" AS DOUBLE) AS bill_may,
    CAST("BILL_AMT6" AS DOUBLE) AS bill_apr,
    CAST("PAY_AMT1" AS DOUBLE) AS paid_sep,
    CAST("PAY_AMT2" AS DOUBLE) AS paid_aug,
    CAST("PAY_AMT3" AS DOUBLE) AS paid_jul,
    CAST("PAY_AMT4" AS DOUBLE) AS paid_jun,
    CAST("PAY_AMT5" AS DOUBLE) AS paid_may,
    CAST("PAY_AMT6" AS DOUBLE) AS paid_apr,
    CAST("default payment next month" AS INTEGER) AS default_next_month
FROM raw_accounts;
