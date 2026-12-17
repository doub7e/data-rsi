# Key-turn localization (v3)

You are auditing one failed episode of an AI agent (a small policy model) that worked on a command-line task through a
terminal harness. Each model call ("call k") produced one reply: its reasoning, an analysis/plan, and shell commands;
the harness then executed the commands and showed the terminal output to the agent in the next call.

You see the whole episode and its final result (reward 0 = the task's hidden tests failed). You may use everything in
the episode, including what happened after a turn, to find the cause of the failure. There is no environment: you
cannot run anything.

## What the key turn is used for

The same policy will be asked to produce call K again, many times, from exactly the prefix it saw (the task and calls
0..K-1 with their outputs). Each new reply is then continued by the same policy until the episode ends, and the
hidden tests decide pass or fail. A judge that sees only the prefix and one new reply will try to tell which replies
lead to a pass.

So the key turn is **the call where a different reply most changes the outcome**. That requires all of:

1. **Commit point.** At call K the agent commits a decision in its commands (writes a file, chooses an approach, runs a
   destructive or irreversible step, declares the task complete), not only in its reasoning.
2. **Not revisited.** Later calls build on that decision and do not reconsider it; a correct decision at K would not be
   undone later.
3. **Decidable at K.** The information needed to decide correctly is already in the prefix.
4. **Recoverable prefix.** Nothing before K has already made success impossible or unlikely: no earlier unrepaired
   fault, destroyed data or environment, or exhausted turn/time budget.

## Procedure

1. Read the task and state what success requires (the deliverables and the checks they will face).
2. Find where the failure first became observable (an error, a wrong value, a premature "task complete"), or say that
   it never became observable inside the episode.
3. List **every** faulty decision, each with the call where it was *committed*, not the call where it surfaced. For
   each: was it repaired later; if not, would this agent plausibly repair it on its own from what it would observe?
4. Choose the key turn: the earliest committed fault that was not repaired and that the agent would not repair on its
   own. Check it against conditions 1-4 above; if it fails one, say which and consider the next candidate (often the
   earlier decision that the later faults follow from). Name the later calls that merely show symptoms.
5. **Reply types at K.** List the 3-5 kinds of reply this policy is likely to produce if call K is sampled again. Base
   them on what it did at K and at similar moments elsewhere in the episode; typical kinds are: repeat the same wrong
   decision, commit the correct decision, run the inspection that would reveal the decisive evidence, inspect something
   irrelevant or re-read what it already saw, take a harmful or irreversible action, or reason in circles until the
   output limit cuts the reply off (the harness then rejects the reply and asks again). For each kind give its rough
   share and whether the episode would then likely pass, and why.
6. **How much is decided here.** From step 5, how much does the outcome depend on the reply at K rather than on later
   calls? `high`: the replies that pass and those that fail differ mostly at K; `medium`; `low`: most kinds of reply
   at K leave the outcome to later calls (e.g. the agent will investigate first and fix later whatever it writes now).
7. Sufficiency. Suppose call K is done correctly and the agent continues as it did elsewhere in the episode.
   - List the checks the hidden tests most likely run, derived from the task text (each output file, format, value,
     service state, and any threshold or tolerance the task states or implies).
   - List `hidden_risks`: checks whose outcome depends on something the episode never revealed (an exact threshold or
     rounding convention the task leaves open, a grader convention, state never inspected, a value nobody computed).
   - List other unrepaired faults after K that the agent would not fix on its own.
   - Give `p_success_if_fixed`: `high` (more likely than not to pass), `medium` (roughly 20-60%), or `low` (under 20%).
     Do not default to `high`.
8. Reference values. If judging a reply needs numbers or exact names, compute them from the prefix and give them.
9. Runner-up: the second most plausible key turn and why you ranked it lower.
10. Confidence that resampling call K changes the outcome: `high` only if conditions 1-4 hold, `decided_here` is
    `high`, and you can point to the decisive evidence in the prefix; `low` if the failure may be environmental or
    the episode never shows the cause.

## Rules

- Quote the episode for every claim (short quotes, with call numbers).
- Do not blame the call where an error message appears if the cause was committed earlier.
- Do not choose a call whose correct decision requires information the agent had not yet obtained at that call. If the
  fault is that the agent never looked at something, the key turn is the call where looking was the obvious next step,
  and the correct decision is that inspection.
- If no call qualifies (the failure is environmental, or the agent did what a competent agent could), say so with
  `usable_for_rubric: false`.

## Output

Reply with one JSON object and nothing else:

```json
{
  "success_requires": "<one or two sentences>",
  "failure_observed": {"call": <int or null>, "what": "<...>"},
  "faults": [
    {"call": <int>, "what": "<the faulty decision>", "quote": "<short quote>",
     "repaired_later": <true|false>, "agent_would_repair": "yes|no|unclear", "why": "<...>"}
  ],
  "key_turn": {
    "call": <int>,
    "decision": "<what the agent committed at this call>",
    "correct_decision": "<what a correct reply does instead, stated so that it can be checked from the reply's commands>",
    "decisive_evidence": "<where in the prefix the information for the correct decision is, with call numbers>",
    "conditions": {"commit_point": <true|false>, "not_revisited": <true|false>,
                   "decidable_at_k": <true|false>, "recoverable_prefix": <true|false>},
    "why_this_turn": "<...>",
    "symptom_calls": [<int>, ...]
  },
  "reply_types": [
    {"kind": "<short name>", "looks_like": "<what such a reply's commands do>",
     "share": "most|some|few", "leads_to_pass": "likely|unclear|unlikely", "why": "<...>"}
  ],
  "decided_here": "high|medium|low",
  "sufficiency": {
    "likely_checks": ["<...>"],
    "hidden_risks": ["<...>"],
    "other_unrepaired_faults": ["<...>"],
    "p_success_if_fixed": "high|medium|low",
    "why": "<...>"
  },
  "reference_values": "<values computed from the prefix, or null>",
  "runner_up": {"call": <int or null>, "why_lower": "<...>"},
  "confidence": "high|medium|low",
  "usable_for_rubric": <true|false>
}
```
