# Data

`duecheck fetch` places `default_of_credit_card_clients.xls` in `data/raw/` (gitignored) and checks its SHA-256.
`duecheck run` builds `data/duecheck.duckdb` (gitignored). Nothing row-level is committed.

Source: UCI Machine Learning Repository, default of credit card clients (Yeh and Lien, 2009), CC BY 4.0, fetched from
github.com/robertofranceschi/Default-Credit-Card-Prediction at commit 974f9031a0847b532212cba37192c12b990c4ca5.
