| variant                   | kind   |   accuracy_pct |   size_kb |   size_gzip_kb |   latency_b1_ms |   latency_b128_ms | backend   |
|:--------------------------|:-------|---------------:|----------:|---------------:|----------------:|------------------:|:----------|
| baseline                  | float  |          91.95 |   3854.44 |        3583.80 |            0.62 |             61.20 | onednn    |
| pruned (structured 50%)   | float  |          92.11 |   1855.44 |        1725.71 |            0.32 |             23.79 | onednn    |
| distilled (student)       | float  |          90.73 |    400.25 |         370.52 |            0.18 |             11.57 | onednn    |
| dynamic quant             | quant  |          91.93 |   1241.37 |        1005.75 |            0.79 |             56.12 | onednn    |
| static quant              | quant  |          88.98 |    991.07 |         894.43 |            0.55 |             12.88 | onednn    |
| pruned+quant              | quant  |          83.87 |    489.25 |         441.26 |            0.46 |              6.65 | onednn    |
| distilled+quant           | quant  |          84.41 |    116.13 |          99.28 |            0.40 |              3.48 | onednn    |
| EXTRA: global 90% pruned  | float  |          92.44 |   3854.44 |         723.53 |            0.63 |             66.96 | onednn    |
| EXTRA: global 90% + quant | quant  |          86.83 |    991.07 |         201.55 |            0.55 |             13.99 | onednn    |