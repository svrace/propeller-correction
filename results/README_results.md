| Model | C_T NRMSE | C_P NRMSE | eta RMSE | LOFO C_T | LOFO C_P | LOFO eta | MLflow run (grouped CV) |
|---|---|---|---|---|---|---|---|
| B0 APC as published | 16.7 % | 13.4 % | 0.051 | 16.7 % | 13.4 % | 0.051 | `8dad58ee` |
| B1 global linear | 14.4 % | 13.3 % | 0.053 | 15.5 % | 13.6 % | 0.062 | `af43c658` |
| B2 Reynolds ridge | 9.9 % * | 9.7 % * | 0.061 (x) | 10.6 % | 12.1 % | 0.068 | `de32a25b` |
| B3 gradient boosting | 8.1 % * | 9.5 % * | 0.054 | 16.8 % | 22.7 % | 0.122 | `0dcc15e2` |
| B3 MLP | 7.9 % * | 8.0 % * | 0.049 | 21.3 % | 21.2 % | 0.169 | `dfab1c7a` |
| B4 K&M model B | 13.7 % | 17.6 % x | 0.076 x | 14.7 % | 23.0 % | 0.107 | `6abd58cd` |
| B4 K&M model A (+ static) | 13.0 % * | 12.9 % | 0.087 x | 14.2 % | 15.7 % | 0.084 | `d7c6c8de` |
| Hybrid: APC + HGB residual | 7.3 % * | 6.9 % * | 0.036 * | 11.7 % | 11.6 % | 0.072 | `595dab5e` |
