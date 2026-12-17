# Direct scoring of key-turn replies (v1, follow-up in the localization session)

<!-- Sent as the next user message in a fork of the localization session (localize-v3) whose key turn equals the
     panel's key turn K, instead of writing a rubric. The code strips this comment, fills {K} and {N}, and appends the
     N replies in a random order (each rendered like the judge's candidates: reasoning clipped to its first and last
     600 words, the visible reply, and the commands the harness would execute). The same replies are scored twice in
     two different random orders, in two separate forks; the two p_pass values are averaged. -->

Your key turn, call K = {K}, has been confirmed. The same policy has now produced call K again {N} times from exactly
the prefix it saw. Each new reply below will be continued by the policy until the episode ends, and the hidden tests
will decide pass or fail. You do not know those outcomes and cannot run anything.

Score every reply by one criterion: **how much it raises the chance that the episode ends in a pass.** Use everything
you know about this episode, including what went wrong after call K in the original run.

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
