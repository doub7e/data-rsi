# Direct scoring of key-turn replies by a fresh session (v1, phase 2A)

<!-- Sent as the first message of a new session (no localization in the conversation). Two arms differ only in
     {MATERIAL_DESC} and the material appended after this prompt: "full" = the whole original episode (task, every call
     with its output, the final result); "prefix" = only the messages the policy saw at call K (task and calls 0..K-1
     with their outputs). "full" is built as the identical prefix text followed by the
     original episode from call K on (original reply at K, later calls, final result), so the two arms see the same
     history before K. The instructions are those of score-direct-v1 with the session-specific sentences removed. The
     code strips this comment, fills {K}, {N}, {MATERIAL_DESC}, {WHO} ("The same policy" for base replies, "An updated
     version of the policy (further trained from the policy that produced the material below)" for GRPO replies) and
     {WHO_SHORT} ("the policy" / "that updated policy"), appends the material, then the N replies in a fixed random
     order (rendered exactly as for score-direct-v1). -->

An AI agent (the policy) works on a task in a Linux terminal through a harness: at each call it replies with its
reasoning, a visible JSON reply, and shell commands that the harness executes; the terminal output comes back in the
next message. Below you get {MATERIAL_DESC}

{WHO} has produced call K = {K} again {N} times from exactly the prefix the policy saw at call K (the task and calls
0..K-1 with their outputs). Each new reply below will be continued by {WHO_SHORT} until the episode ends, and the
hidden tests will decide pass or fail. You do not know those outcomes and cannot run anything.

Score every reply by one criterion: **how much it raises the chance that the episode ends in a pass.** Use everything
in the material below.

## How to judge

- What counts is what the reply does: the commands the harness would actually execute and that take effect. Text that
  is only printed, echoed or written to a file the task does not use changes nothing. The plan text matters only
  insofar as it will steer the next calls.
- Ignore a reply's claims about itself ("this is verified", "the task is complete"); judge what it actually does.
- A reply cut off at the output limit executes nothing; the harness rejects it and asks again.
- Length, style and confidence of a reply do not matter.
- Compare the replies with each other and use the whole range: different replies should get different values when
  they differ in what they do.

## Output

Reply with one JSON object and nothing else:

```json
{
  "replies": [
    {"id": "<id from the reply header>",
     "does": "<one sentence: what the executed commands do>",
     "p_pass": <integer 0-100: your estimate of the chance that the episode ends in a pass after this reply>,
     "why": "<one sentence>"}
  ],
  "ranking": ["<ids from most to least likely to pass>"]
}
```

Include every reply exactly once in `replies` and in `ranking`.
