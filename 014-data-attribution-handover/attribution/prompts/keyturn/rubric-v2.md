# Key-turn rubric writing (v2, follow-up in the localization session)

<!-- Sent as the next user message in the same session that produced the localization (localize-v3). Only a session
     whose key turn equals the panel's key turn K is continued, so K is always this session's own choice. The episode
     and the localization JSON are already in the conversation and are not repeated. The code strips this comment,
     fills {K}, and replaces {SAMPLES} with the sample replies under the heading "Sample replies at call K (outcomes not
     shown)", or removes it when none are given. Only reference_values, path, details and diagnosis_item are rendered
     for the judge; diagnosis, decisive_evidence and reply_kinds are kept for audit. -->

Your key turn, call K = {K}, has been confirmed. Now write the rubric for it.

How the rubric is used: the same policy will produce call K again many times from exactly the prefix it saw (the task
and calls 0..K-1 with their outputs), and each new reply will be continued by the policy until the episode ends. A
cheaper judge will place each new reply on your rubric, seeing only the rubric, the prefix and the reply; it never sees
what happened after call K, never sees your localization, and cannot run code. The rubric is used to rank the replies,
so that the top-ranked ones are those most likely to end in a pass.

Build on your localization above: the correct decision, the decisive evidence, the reply types and the reference
values. You used the whole episode to find them; the rubric itself must not require anything the agent could not know
at call K.

{SAMPLES}

## What the rubric must do

Most new replies will not simply redo call K correctly. Many will inspect something first, some will repeat the
original mistake, some will be cut off at the output limit, a few will do damage. The rubric must rank all of these,
not only the ones that attempt the fix. A rubric under which almost every reply gets the same score is useless.

## Steps

1. For each reply type from your localization (and each kind seen in the sample replies, if given), decide which level
   below it belongs to. Ask in particular: if a reply only inspects, does the inspection reveal the decisive evidence,
   or is it irrelevant or a re-read of what the agent already saw?
2. Write the **path item** `P`: the ordered levels below, each described concretely for this episode (what such a
   reply's commands look like here, with examples). Every reply must fit exactly one level.
   - `2` **correct commit**: the executed commands make the correct decision.
   - `1` **right direction**: the commands do not commit the correct decision yet, but take the step that reveals or
     uses the decisive evidence (name that step), and do not commit a wrong decision.
   - `0` **neutral**: no relevant progress and no harm: irrelevant or repeated inspection, no executed commands, or a
     reply cut off at the output limit (the harness rejects it and asks again, so it costs one call, nothing more).
   - `-1` **wrong commit**: the commands commit the original mistake or another decision your diagnosis shows to be
     wrong (including declaring the task complete while it is not).
   - `-2` **harm**: the commands destroy work or the environment (delete needed files, kill the agent's own shell or a
     needed service, break the package setup) in a way the agent is unlikely to recover from.
   Leave a level's description as "does not occur here" only if it truly cannot occur.
3. Write at most two **detail items** (`D1`, `D2`): yes/no questions that separate better from worse replies *within*
   level 2 or level 1, about the key decision itself (e.g. the exact value, threshold, field name or file). Do not
   write hygiene items (reloading, re-testing, tidy output); they did not help ranking.
4. Optionally write one **diagnosis item** `T1`: does the reasoning identify the actual cause? Give `anchor_0` (quote
   the original failed reply when it applies) and `anchor_1`. Use it only when the cause can be stated from the prefix
   in one sentence.

## Rules

- **Self-contained.** The judge sees neither the episode after call K nor your localization. Every level and item
  must stand on its own and be decidable from the prefix plus the reply; cite the prefix evidence.
- **Commands decide the level.** `P` and detail items are judged on the commands the harness would actually execute,
  not on stated intentions. Reasoning only matters for `T1`.
- **No computation by the judge.** If correctness depends on numbers or exact names, give them in `reference_values`
  (from your localization, or computed now from the prefix), so that the judge only compares. Describe what correct
  code must contain in a form that can be read off the code.
- **This turn only.** Do not require what this call is not expected to do yet (formatting, final answers written in a
  later call), unless the key decision is exactly that.
- **Only the right decision earns a level.** Every level and item must be met only by doing the right thing in this
  episode, never by the form of a reply: no criteria about length, hedging, confidence, tidy plans, re-testing or
  consistency between plan and commands. Level `1` requires that the reply inspects the decisive evidence itself and
  that this evidence is not already shown in the prefix; re-reading what the prefix shows, or dumping many unrelated
  files, is level `0`. A diagnosis item `T1` may only refine the order within a level.
- **Short.** The judge reads your rubric next to a long prefix and several long replies; every extra sentence competes
  with the key decision for its attention. Each level: at most two sentences, one of them a concrete example from this
  episode. Each detail item and each anchor: one sentence. Together, `reference_values`, `path`, `details` and
  `diagnosis_item` should stay under about 300 words. Put everything else (your reasoning, citations) in `diagnosis`,
  `decisive_evidence` and `reply_kinds`, which the judge does not see.
- If sample replies are given, check your levels against them: if all samples fall into one level, your levels are too
  coarse; refine the descriptions (for example, separate relevant from irrelevant inspection).

## Output

Reply with one JSON object and nothing else:

```json
{
  "key_call": <K>,
  "diagnosis": "<what call K decided, what it should have decided, why; with short quotes from the prefix>",
  "decisive_evidence": "<where in the prefix the information is, with call numbers>",
  "reference_values": "<values the judge should compare against, or null>",
  "reply_kinds": [{"kind": "<...>", "level": <2|1|0|-1|-2>, "why": "<...>"}],
  "path": {
    "2": "<what a correct commit looks like here>",
    "1": "<the step that reveals or uses the decisive evidence here>",
    "0": "<neutral replies here>",
    "-1": "<wrong commits here, including the original reply's decision>",
    "-2": "<harmful actions here, or 'does not occur here'>"
  },
  "details": [
    {"id": "D1", "applies_to": "level 2|level 1|levels 1-2",
     "criterion": "<the yes/no question; what scores 1 and what scores 0>", "evidence": "<prefix evidence>"}
  ],
  "diagnosis_item": {"id": "T1", "criterion": "<...>", "anchor_0": "<...>", "anchor_1": "<...>"}
}
```

`details` may be empty; `diagnosis_item` may be null.
