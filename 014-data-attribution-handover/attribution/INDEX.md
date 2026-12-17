# LoRIF gradient indexes

## B300 trajectory index

The full trajectory index was submitted on 2026-12-02 as two one-B300
RunAI jobs, `lorif-audit-traj-i0-1202a` and `lorif-audit-traj-i1-1202a`.
The [frozen configuration](configs/trajectory-index.json) covers all 9,437
published trajectories. Each trajectory contributes one rank-4 factor record
for its mean supervised-token NLL gradient. Sequences over 40,960 tokens use
windows with 2,048 tokens of context overlap. Each target is counted once.
Gradient checkpointing is disabled.

The [pilot](runs/trajectory-b300-pilot/REPORT.md) estimates 8.97 B300-hours,
or about 4.5 hours with two B300s continuously allocated. The
`data-rsi-lorif-trajectory-1202a.service` supervisor follows the jobs and
publishes committed progress in `runs/trajectory-index/progress.json`.
The factors and per-shard commit records live in
`runs/trajectory-index/factors/`. Use its `manifest.json` for complete-corpus
reads after both workers finish. A restarted worker resumes at the first
uncommitted shard in its partition.

## Query and attribution compatibility

| Index | Query gradient and attribution GPU | Runtime |
|---|---|---|
| B300 trajectory index | B300 | Torch 2.13.0+cu130, CUDA 13.0, Torch Flash SDPA |
| H200 assistant-turn index | H200 | Torch 2.8.0+cu128, CUDA 12.8, FlashAttention 2 |

Use the image and numeric settings in
[the compatibility profiles](configs/attribution-compatibility.json).
A query job must call `require_cuda_profile` before computing gradients and
save its returned identity with the model revision and per-module projection
hashes. At scoring time, `BundledFactorStore.validate_query` verifies the
query metadata and the actual CUDA device. For the retained H200 shards, use
`require_attribution_compatibility` with the
[H200 identity](runs/index/attribution-identity.json) and read the committed
turn IDs from the shard markers. The H200 job was cancelled after 19,968
turns. Those turns are the available attribution corpus for that index.

## H200 assistant-turn index

The H200 pilot and retained partial index use the pinned training image.
Execution records live in this experiment directory.

| Path | Purpose |
|---|---|
| `configs/index.json` | Pinned model, public dataset, LoRIF source and image, projection and schedule |
| `runs/assets/result.json` | Resolved Hugging Face snapshot paths and dataset checksums |
| `runs/prepare/rows.arrow` | Flat ChatML token sequence per published row |
| `runs/prepare/turns.jsonl` | Contiguous index → published row, assistant message position, prefix and target spans, exact content fingerprint |
| `runs/prepare/result.json` | Original row and assistant-turn counts, encoding variants, length and context-window statistics |
| `runs/pilot/result.json` | Numerical regression checks, rank selection, throughput measurements, projection hashes |
| `runs/index/factors/shard-*.safetensors` | Bundled projected gradient factors, BF16 at rest |
| `runs/index/factors/shard-*.json` | Shard commit markers with contiguous row span and checksum |
| `scripts/bundled_store.py` | LoRIF FactorStore-compatible access to a layer or a shard |

The collector adapts the official two-sided JL projection and block-power factorization.
An assistant turn uses the training-style LLaMA-Factory `qwen3_nothink` replay with a
loss on the current response. This is the repository's verified OTA training convention.
The exact original cold-start trainer preprocessing is still unconfirmed. The
official inference Jinja can render earlier reasoning differently. Keep both roles
explicit when making query gradients.

For the H200 turn index, the 40,960-token limit is applied by truncating earlier context when necessary.
If one assistant target alone reaches the limit, multiple causal windows cover its
target and the projected gradients accumulate before factorization. The preparation
report itemizes those cases. Exact duplicates remain individually addressable so
the index can recover both their published multiplicity and their shared fingerprint.
The board shows an original-dialogue preview of the first 128 published rows.

After the B300 index completes, use the experiment and LoRIF scripts on PYTHONPATH:

```python
from bundled_store import BundledFactorStore

store = BundledFactorStore("runs/trajectory-index/factors")
first_module = store.module_names[0]
shard = store.load_shard(first_module, 0)
assert shard.batch_size == store.shard_range(0)[1] - store.shard_range(0)[0]
```

Select the same model, replay renderer, target mask, projection seed and normalization,
and match the per-module projection hashes when preparing queries. Curvature and audit
queries are later stages. The pilot's held-out-turn dot-ranking proxy measures
compression distortion within the training corpus.

Full index shards contain at most 64 turns. Shorter shards bound work replayed after an interruption. This setting does not change turn IDs or gradient math.

The completed census found 205,393 assistant turns in 9,437 rows. It retained 79,642,069 supervised target tokens and 3,128,599,820 replay tokens. The context cap affected 4,343 prefixes and no target required splitting. All rows used the standard qwen3_nothink path.

The 128-turn H200 pilot selected factor rank 4.
Masked loss matched conventional logits/labels on the numerical check.
Maximum relative projected-gradient error against explicit projection was
1.02e-06. Within-corpus signed dot top-10
overlap median was 100%, with median retained
Frobenius energy 83.7%.
The dense-reference score here is gradient dot product, without inverse curvature.

The original full H200 turn index was estimated at 74.04 GiB of factor
payload. At 0.299 turns/s per H200,
205,393 turns need roughly 95 hours with both workers continuously scheduled.
This is an estimate before scheduling, restarts and additional I/O.
