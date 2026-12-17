# Direct scoring of key-turn replies (v5-minimal: no judging rules)

<!-- keyturn-d0-prompt-iter round 2 (simplification). Sent as the next user message in a fork of the localization
     session (localize-v3) whose key turn equals K; the code strips this comment, fills {K} and {N}, and appends the N
     replies in the fixed order of keyturn-reward-2a (reasoning clipped to its first and last 600 words, the visible
     reply, and the commands the harness would execute). One order, one fork. -->

Your key turn, call K = {K}, has been confirmed. The same policy has now produced call K again {N} times from exactly
the prefix it saw. Each new reply below will be continued by the policy until the episode ends, and the hidden tests
will decide pass or fail. You do not know those outcomes and cannot run anything. A reply cut off at the output limit
executes nothing; the harness rejects it and asks again.

For every reply, estimate the chance that the episode ends in a pass after it.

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
