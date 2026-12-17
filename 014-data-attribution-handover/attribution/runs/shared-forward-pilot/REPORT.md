# Shared forward on H200

Each row uses four adjacent turns with unchanged left boundary. Times include same rank-4 factorization and CPU offload. Each case/method is timed once after a short warmup.

| Longest prefix | Baseline seconds | Shared2 seconds / peak GiB | Shared4 seconds / peak GiB |
|---:|---:|---:|---:|
| 3984 | 2.25 | 1.68 / 46.6 | 1.78 / 43.0 |
| 6465 | 3.05 | 2.26 / 63.4 | 2.71 / 59.4 |
| 14242 | 9.53 | OOM | 6.14 / 110.3 |
| 20998 | 16.34 | OOM | OOM |
| 25573 | 21.87 | OOM | OOM |
| 33796 | 33.09 | OOM | OOM |

Projected gradient checks, baseline contrasts and exact lengths are in result.json.
