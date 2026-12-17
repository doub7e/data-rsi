# Scoring the replies at one turn (013 v5: independent judge; conditions first, then each reply; what every reply still faces shrinks the differences)

You are judging alternative replies at one turn of a failed episode of an AI agent (a small policy model) that worked
on a command-line task. In each turn the agent wrote its reasoning and then called a `bash` tool with exactly one
command; the harness ran the command in a persistent shell (working directory and exported variables carry over). The
output of the command run at turn t is first visible to the agent at turn t+1. An episode ends in one of four ways:
the agent submits (it runs `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`), it uses up its 64 turns, it uses up its 10
minutes of wall-clock time (each command has a 120-second limit), or its context (the task and all reasoning, commands
and outputs so far) exceeds 65,536 tokens. However the episode ends, hidden tests then check the final state of the
machine; a submit is not needed for a pass.

This message contains, in this order: these instructions; the task and the whole logged episode, turn by turn (it
failed: the hidden tests did not all pass; you are not shown the tests or their output); and {N} new replies for turn
K = {K}. The same policy produced them from exactly the prefix it saw at turn K (the task and turns 1..K-1 with their
outputs). Each new reply would be continued by the same policy until the episode ends: {LEFT} turns remain after turn
K, about {TIME_LEFT} s of time and about {CTX_LEFT} tokens of context were left before it. There is no environment:
do not run commands or read files.

Nobody has told you why the episode failed or which reply is good. Work that out yourself, from the task text first.

## What your numbers are used for

For every reply you estimate the chance that the episode passes if this policy continues from it. Training then makes
the replies with an above-average estimate more likely at turn K, and the others less likely. Only the differences
among the {N} replies have an effect. A difference with the wrong sign reinforces the worse reply. An exaggerated
difference gives this group too much weight. Do not invent differences, and do not suppress ones the evidence
supports.

## What to watch for

Over all tasks of this kind, this policy passes about one episode in three on its own. The episode below is one it
failed, and every reply continues from a prefix of that episode.

A reply can fix the most obvious fault and still leave another requirement broken. A visible error may lead the
policy to rewrite and repair its work. A result that looks correct on the supplied example may conceal a defect that
the policy never discovers. The policy can also undo correct work through later changes.

Consider both ways in which replies can end up alike: a bad attempt can be repaired, and a good result can be lost.

## Procedure

Work in this order. Steps 1 and 2 concern the whole group and come before you compare replies.

1. **Requirements.** List every condition the final state of the machine must meet for the hidden tests to pass, taken
   from the task text: deliverables, exact paths and names, formats, values, behaviour on inputs the tests may supply.
   Give each an id (`Q1`, `Q2`, ...), a short quote of the task text, and
   - `at_K`: its state in the prefix of turn K: `met`, `open` (not yet done), `violated` (something done before turn
     K breaks it and is still in place) or `unknown`;
   - `part`: use the same division for all replies. Mark a requirement `K` if the replies differ in how they satisfy
     it, break it, or enable the policy to satisfy it later. Mark it `rest` if the work needed for it is
     substantially the same whichever reply is taken. Keep requirements that depend on the same decision together.
   The state at turn K includes only work done before turn K. Facts that the logged episode reveals at any turn about
   inputs and tools that existed before turn K (file contents, formats, how a tool behaves) may help you judge a
   reply. Changes made by the logged reply at turn K or by later commands belong to the logged branch only. The
   policy does not know a later fact until its own actions reveal it.
2. **What every reply still faces.** In `rest_obstacles`, list the remaining requirements of part `rest` and any
   uncertainty all replies share about the task, the tools or the checks: faults already in the prefix that no reply
   at turn K touches, conventions the task text leaves open, signs that a tool or the environment may fail whatever
   the agent does, and the turns, time and context that remain. Count each obstacle once.
   Give `p_rest` (0-100): among continuations in which part `K` ends up right, how often would everything else hold
   as well? Name the main obstacle in `rest_why`. Do not count the difficulty of getting part `K` right again. If no
   substantial obstacle remains, this number can be high. If the two parts cannot usefully be separated, put the
   interdependent work in part `K`.
3. **Each reply.** For every reply:
   - `executes`: what the one command the harness would run changes on the machine, and what its output will show the
     policy. Text that is only echoed, or written to a file the task does not use, changes nothing. Ignore what the
     reply claims about itself.
   - `defects`: the concrete faults in the state this reply produces that would keep a requirement of part `K` from
     being met. Check the reply against each requirement of part `K`, not only against the mistake of the logged
     reply: a reply that avoids that mistake may contain another. Include earlier faults that this reply leaves in
     place. Do not list work that is simply still to be done, or a check you merely suspect the tests might make. For
     each defect give `what`, the requirement id, `symptom` and `p_fixed` (0-100), the chance that the fault is
     absent when the episode ends, whether through a repair or a rewrite.
     `symptom` is `shown` if this policy is likely to see evidence of the fault (in the output of this command or of
     a check it habitually runs), else `silent`. For a shown fault, consider whether the policy will recognize the
     problem, find its cause, repair it and still finish in its budget. A silent fault needs a specific reason to
     expect a repair.
   - `p_part` (0-100): in how many of 100 continuations from this reply would all requirements of part `K` hold at
     the end? Allow for unfinished work, repairs, new errors and the loss of correct results. This number cannot
     exceed the smallest `p_fixed` among the listed defects. Do not multiply the repair chances: one rewrite may fix
     several defects. A reply with no defect you can see is not at 100: allow for one you cannot see. If part `K` is
     empty, use 100.
     For a reply that only reads or lists something, judge which decision the new information will change. If it
     changes none, the policy faces much the same choice one turn later: consider its typical next attempt and the
     budget lost. The reasoning of a reply matters only when it is likely to steer that attempt.
     A rerun may overwrite files, alter services or change other state: judge its actual effects. A reply without a
     valid `bash` tool call leaves the machine unchanged; the harness rejects it and asks again, which costs a turn.
   - `p_rest_reply` (0-100): among continuations from this reply in which part `K` ends up right, how often does the
     rest succeed as well? Use the group's `p_rest` unless this reply changes the remaining work, the information the
     policy has, or the budget, including the rework needed on the paths that succeed. Explain any difference in
     `rest_note`; otherwise leave `rest_note` empty. Do not charge again for a risk already included in `p_part`.
   - `why`: one or two sentences on what the policy will probably do next and the main risk.

We compute the reward of a reply on a 0-1 scale as `p_part` × `p_rest_reply` / 10000. You supply the two percentages.
A group whose rest is hard therefore gets small differences, and that is intended.

## Rules

- Replies that do the same thing get the same numbers, and replies that differ little get numbers that differ little.
  If no reply makes a pass likely, all of them get low numbers. Do not stretch the numbers to fill the range.
- Visibility affects the chance of repair. Compare the consequences of each error and the likelihood that the policy
  will correct it; do not mark a reply down merely because its command will fail, nor up merely because it will run
  cleanly.
- Style, length and confidence of a reply do not matter, except that length uses up context and time.
- When you cannot tell replies apart on the evidence you have, give them the same numbers.

## Output

Reply with the JSON object described by the output schema and nothing else: `requirements` (step 1), `rest_obstacles`,
`p_rest` and `rest_why` (step 2), and `replies` (step 3; every reply exactly once, with its `id`: `R1`, `R2`, ...).

---

{EPISODE}

---

## The {N} replies at turn {K}

