| Regime | Method | seeds | NDCG@10 mean ± std | min–max | HR@10 mean ± std | original seed 2026 | gap to Ours (mean ± std) |
|---|---|---:|---:|---:|---:|---:|---:|
| warm | LightGCN (S) | 10 | 0.315 ± 0.001 | 0.313–0.316 | 0.564 ± 0.002 | 0.315 | -0.078 ± 0.001 |
| warm | LightGCN (L0) | 10 | 0.293 ± 0.002 | 0.291–0.296 | 0.544 ± 0.002 | 0.294 | -0.099 ± 0.002 |
| warm | LightGCN (H) | 10 | 0.260 ± 0.001 | 0.259–0.262 | 0.494 ± 0.004 | 0.262 | -0.132 ± 0.001 |
| warm | LightGBM (interactions) | 10 | 0.473 ± 0.001 | 0.471–0.475 | 0.732 ± 0.002 | 0.475 | +0.080 ± 0.001 |
| warm | LightGBM w/o popularity trends | 10 | 0.400 ± 0.002 | 0.397–0.403 | 0.661 ± 0.002 | 0.398 | +0.007 ± 0.002 |
| cold | LightGBM + tags (no age) | 10 | 0.188 ± 0.001 | 0.186–0.190 | 0.303 ± 0.002 | 0.188 | -0.483 ± 0.001 |
| cold | LightGBM + age | 10 | 0.517 ± 0.001 | 0.515–0.520 | 0.769 ± 0.003 | 0.519 | -0.154 ± 0.001 |
| cold | LightGBM + age + tags | 10 | 0.593 ± 0.001 | 0.591–0.594 | 0.822 ± 0.002 | 0.594 | -0.078 ± 0.001 |

Ours (logistic, deterministic fit): warm 0.393, cold 0.671 NDCG@10. Std is the sample std over seeds (training randomness only; questions and candidates are fixed).
