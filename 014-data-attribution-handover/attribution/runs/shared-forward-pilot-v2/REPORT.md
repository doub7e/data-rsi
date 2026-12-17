# Shared forward on H200

Each row uses four adjacent turns with unchanged left boundary. Times include same rank-4 factorization and CPU offload. Each case/method is timed once after a short warmup.

| Longest prefix | Baseline seconds | Shared2 seconds / peak GiB | Shared4 seconds / peak GiB |
|---:|---:|---:|---:|
| 3984 | 2.27 | 1.76 / 42.9 | 1.81 / 43.0 |
| 6465 | 3.10 | 2.30 / 59.2 | 2.67 / 59.4 |
| 14242 | 9.54 | 6.43 / 110.1 | 6.09 / 110.3 |
| 20998 | 16.37 | OOM | OOM |
| 25573 | 21.89 | OOM | OOM |
| 33796 | 33.03 | OOM | OOM |

Projected gradient checks, baseline contrasts and exact lengths are in result.json.

## Interpretation of the paired test

The retest released each completed block's local activation references before
running the next block, and measured gradient agreement in float64. The first
attempt's 14K Shared2 OOM did not reproduce after that change. The corrected
RunAI workload exited 0.

- Disabling checkpointing alone sped up the three short/medium cases by
  1.18x to 1.27x. With the same checkpointing settings, Shared2 added
  1.09x to 1.17x versus the separate replay control.
- Across successful paired cases, scalar losses matched in this run.
  Minimum projected cosine relative to the production baseline was 0.999897,
  and the maximum relative gradient L2 error was about 1.50%. Numerical
  differences are measured before rank-4 compression.
- The 21K, 25.6K and 33.8K cases exhausted H200 memory for both shared variants.
- In a simple within-row pairing of the full index ledger, pairs with matching
  left boundary and longest prefix at most 16,384 tokens account for
  1,011,034,385 of 3,128,599,820 replay tokens (32.3%). This is a token
  fraction, and actual supported lengths and compute savings depend on memory
  headroom and measured throughput across the full workload.
