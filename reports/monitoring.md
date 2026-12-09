# Batch monitoring replay

Reference: validation split, mean PD 0.2215. Status rules: blocked = contract failure; alert = score or feature PSI >= 0.25; warn = PSI >= 0.1 or contract warnings.

| batch | rows | status | detail | score PSI | max feature PSI | mean PD | observed default rate | ROC-AUC | decline rate |
|---|---|---|---|---|---|---|---|---|---|
| clean_1 | 1000 | ok | - | 0.007 | 0.021 (log_limit) | 0.227 | 0.204 | 0.794 | 0.337 |
| clean_2 | 1000 | ok | - | 0.008 | 0.013 (pay_ratio_avg) | 0.220 | 0.224 | 0.775 | 0.323 |
| clean_3 | 1000 | ok | - | 0.010 | 0.009 (pay_ratio_avg) | 0.225 | 0.248 | 0.774 | 0.340 |
| clean_4 | 1000 | ok | - | 0.009 | 0.013 (pay_ratio_avg) | 0.220 | 0.235 | 0.790 | 0.314 |
| clean_5 | 1000 | ok | - | 0.006 | 0.011 (age) | 0.219 | 0.204 | 0.813 | 0.319 |
| clean_6 | 1000 | ok | - | 0.005 | 0.016 (age) | 0.213 | 0.212 | 0.804 | 0.314 |
| shifted_population | 1000 | alert | PSI log_limit 0.61 | 0.099 | 0.615 (log_limit) | 0.266 | 0.288 | 0.775 | 0.212 |
| undocumented_codes | 1000 | warn | undocumented codes above 2% | 0.011 | 0.009 (log_limit) | 0.210 | 0.218 | 0.773 | 0.303 |
| corrupted_fields | 1000 | blocked | adult age; education 0-6; limit is positive; no missing inputs | - | - | - | - | - | - |
