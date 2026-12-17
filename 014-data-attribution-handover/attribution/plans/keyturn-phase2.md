# Key-turn reward, phase 2 (plan, 2026-12-09, user approved the order 1 → 2 → 3)

## Where we are

- Task: a policy (OpenThinkerAgent-8B-ColdStartSFTForRL, Terminus-2 ChatML harness) fails terminal tasks. For a failed
  trajectory, a "key turn" K is localized (4 LLM localizers, majority vote). At the prefix (task + calls 0..K-1) the policy
  resamples 24 replies for call K; each reply is continued once by the same policy to the end and graded by the original
  verifier -> pass/fail per reply. A "context" = one such prefix with its 24 labelled replies.
- 17 usable contexts (keyturn-val, TB-dev tasks with 0 < solved < 4 in a 70x4 baseline); 16 have both outcomes.
- Scorers compared offline (runs/keyturn-v3-eval/result.json): direct scoring (the localization session, forked, gives
  p_pass to all 24 replies at once, two orders averaged) AUC 0.669 [0.563, 0.762], BoN-16 0.456 vs random 0.353;
  rubric v1 (written by a fresh session) + Haiku judge AUC 0.60-0.66; rubric v2 (written in the localization session) +
  Haiku judge AUC 0.558 ~ random. All in-sample: prompts were designed while looking at these contexts.
- Offline single-step GRPO feasibility (keyturn-grpo-a/b, eval keyturn-grpo-eval, finishing tonight): LoRA r64, 3 epochs
  on 15 contexts; reward A = real outcome, B = direct p_pass/100. Interim: on the training prefixes (new samples, same
  seeds as a base arm) A and B both ~+0.07 over base, CI crosses 0; B ~ A. Held-out (4 other tasks, base 1/96): gain
  only on one context. Large k3-KL spikes on single tokens of negative-advantage replies (B worse).

## Phase 2A - offline scorer / reward comparison, development (API only, starts now)

Data: the 17 contexts (24 base replies each) + base-train (16 more base replies on 15 contexts, new seeds, outcomes)
+ the A and B trained-policy replies on the same prefixes (16 each, outcomes). The trained-policy replies test whether
a scorer still ranks replies once the policy has moved (what matters for RL).

Variants (all scored within a context, metric = within-context AUC, BoN-k; also Spearman of group-standardized score
vs outcome):
- D0 direct-v1 as now (session saw full trajectory incl. final outcome = hindsight).
- D-nohind: the same direct prompt, but the scoring session only sees the prefix up to K (no later calls, no outcome,
  no localization reasoning) -> value of hindsight.
- D-model: direct-v1 with other localizer models' sessions (Haiku / Opus / Astra), cost vs quality.
- D-rank: listwise ranking / pairwise tournament instead of absolute p_pass (GRPO only uses the within-group order).
- R1: rubric v1 + Haiku judge (existing scores) as reference.
- Prompt iterations of direct (score-direct-v2...) made only on fold 1 of a fixed 2-fold split by task (seed 20261209),
  checked on fold 2; no prompt edits after seeing fold-2 numbers except to fix bugs.

## Phase 2B - new contexts: POSTPONED (user, 2026-12-09 ~21:30 UTC: too slow). 2A uses only existing data; its
## held-out check is the 2-fold task split, plus the 4 old held-out prefixes (mlflow, flood, datacenter, css-retry) whose
## base / A / B replies already have outcomes (flood has passes in the A/B replies). Original 2B design kept below.

### (postponed) new contexts (GPU + CPU)

- Pool: OpenThoughts-Agent-v1-RL, 728 native task images (009-ota-environment-resampling/tasks/native/rl; synthetic
  NL2Bash / terminal automation, agent timeout 600 s). Sample 160 tasks with a fixed seed; base policy, same harness and
  sampling as the TB-dev baseline, 4 repeats -> keep tasks with 0 < passes < 4 (expected ~40 if the TB-dev rate holds).
- Per kept task: the lowest-repeat failed trajectory -> localize-v3 (4 models, majority) -> resample 24 at K ->
  continue each once -> outcomes. Contexts with 0 passes in 24 stay recorded but are not discriminative.
- Split new contexts by task, fixed seed, before any outcome is seen: half "scorer test + GRPO held-out", half "GRPO
  extra training".

## Phase 2C - frozen test

Run the frozen 2A variants once on the scorer-test half; pick the top 1-2 reward schemes (plus outcome reward as an
upper bound).

## Phase 3 - GRPO

Train on old 15 + new training half with the chosen rewards; evaluate on the held-out half (~20 contexts x 16 samples,
same seeds across arms, base arm on same hardware) + the 4 old held-out contexts. Same hyperparameters as phase 1 unless
2A/2B give a reason; report per-epoch adapters (epoch 1 had no KL spikes).

## Budget / constraints

- API: 2A roughly USD 50-150; 2C ~100. Model safety refusals are recorded once, never retried or rephrased.
- Compute: preemptible RunAI (project over quota). B300 for vLLM serves, CPU interactive workers for sandboxes,
  A100/H200 for training. Jump host does only light control.
- Everything recorded on the experiment board; null rewards handled by the pre-registered same-seed rerun rule.

## 2A as executed (revised after Astra review, session 01a25cb3-fbf5-7ea3-8d58-fae934012edb; 2B postponed by user)

- Primary metric: within-group Pearson correlation of score vs outcome on GRPO-eligible rows (not truncated, outcome
  not null) - GRPO uses (r - mean)/std, so magnitudes matter, not only the order (B rows: mean AUC 0.666 but mean
  Pearson 0.259; 1a87dfeb AUC 0.857, Pearson 0.016). Groups whose outcomes are all equal are excluded; a constant score
  in a mixed group counts as 0. Secondary: AUC, BoN-4/8 on all rows; baselines random and completion length.
- Strata reported separately (each continued by its own policy): val (keyturn-val, 24 base replies), bt (base-train,
  16 base replies, new seeds), a (16 replies of GRPO-A), b (16 of GRPO-B), heldout-{base,a,b} (4 old held-out prefixes).
- Arms (Sonnet, one random order per group, same order across arms):
  D0 = fork of the localization session (score-direct-v1), only where that session voted K (= the prefix's K);
  F-full = fresh session, neutral direct prompt + the complete original episode (all calls, final result) + K;
  F-prefix = fresh session, same neutral prompt + only the prefix the agent saw at K (no later calls, no result) + K.
  F-full - F-prefix = value of the logged episode (original K reply + suffix + result) given a hindsight-chosen K;
  D0 - F-full = value of continuing the localization session. D-rank = the ranking field of each output (free).
- No prompt-iteration rounds (8 contexts per fold cannot separate prompt edits); R1 (v1 rubric + Haiku judge) only
  where it already exists (val stratum).

### 2A amendment (2026-12-09, before any analysis was run)
- Scorer output that fails the format check (not a safety refusal), e.g. `replies 23 != 24`: one retry with the same
  input, for every arm alike. The first failure is kept as `<ctx>__<stratum>.failed-try1.json`. If the retry also fails,
  the group is missing for that arm and drops out of the paired comparisons that need it. Safety refusals: recorded once,
  never retried.
- First case: full / amuse-install|val (`replies 23 != 24`).
- ho-base has only one mixed group (css-retry: 1 pass in 24). mlflow, flood and datacenter are 0/24 for the base model,
  so they carry no within-group signal. Held-out evidence therefore comes mainly from ho-a and ho-b (flood is mixed there).
- Refusal incident (2026-12-09 22:47Z), d0 / broken-python|a: the Sonnet safety classifier stopped the output partway and
  the explanation came back as an ordinary result (is_error False). The wrapper took it for a parse failure and retried
  3 times, all refused. I then applied the format-failure retry above once more without reading the error text, and
  that call returned a valid score. Against the refusal rule this result is excluded. It is kept as
  `scores/d0/broken-python__a.excluded-after-refusal.json` and that group counts as missing (refusal) for d0. The wrapper
  now raises REFUSAL at once when an unparseable result mentions a safety classifier or "safeguards flagged". From now
  on the format-failure retry is only applied after reading the error and confirming it is not a refusal.

## 2A result (2026-12-10 00:20 Z)
All 7 strata scored (56 groups, 17 contexts, $54.9). Pearson, all strata: d0 0.317, full 0.335, prefix 0.304, length 0.076.
All paired differences ≤0.05 with CIs crossing 0. On GRPO-model replies: 0.37 / 0.38 / 0.37. d0 had 4 refusals; full and
prefix had 0. Recommended reward for phase 3: prefix (full as second candidate). Phase 3 and 2B wait for the user.
