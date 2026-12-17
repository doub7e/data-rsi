# B300 trajectory-level LoRIF timing

One B300 with BF16 model weights, batch 1, and no gradient checkpointing. Window cap 40,960 and context overlap 2,048. All assistant target tokens are covered exactly once and each trajectory has a single token-mean loss and rank-4 factor record.

| Raw token band | Corpus trajectories | Mean seconds | Max reserved GiB |
|---|---:|---:|---:|
| 0–8,192 | 383 | 1.16 | 56.9 |
| 8,192–16,384 | 2722 | 1.54 | 95.8 |
| 16,384–24,576 | 2784 | 2.67 | 135.2 |
| 24,576–32,768 | 1687 | 4.27 | 178.4 |
| 32,768–40,960 | 1139 | 6.26 | 220.1 |
| >40,960 | 722 | 8.11 | 228.8 |

Length-weighted estimate **8.97 hours** for 9,437 trajectories on one B300.
Timing includes forward/backward, projection, rank-4 factorization, host transfer and shard writes. Model loading, queueing, and preemptions are excluded. The observed-min/max extrapolations describe pilot variability.
