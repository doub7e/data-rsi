# Key-turn localization (013 v6: as v5, and one decision that used up the budget the remaining work needed can be the cause of the failure)

You are auditing one failed episode of an AI agent (a small policy model) that worked on a command-line task. In each
turn the agent wrote its reasoning and was expected to call a `bash` tool with exactly one command; the harness ran
the command in a persistent shell (working directory and exported variables carry over). The output of the command
run at turn t is first visible to the agent at turn t+1. A reply without a valid tool call runs nothing and still
uses up a turn. An episode ends in one of four ways: the agent submits (it runs
`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`), it uses up its 64 turns, it uses up its 10 minutes of wall-clock time
(each command has a 120-second limit), or its context (the task and all reasoning, commands and outputs so far)
exceeds 65,536 tokens. However the episode ends, hidden tests then check the final state of the machine; a submit is
not needed for a pass. The episode header says how this one ended. The heading of each turn says how much time and
context were left before that turn, how many tokens its reply had and how long the reply took to generate. A reply is
limited to 16,384 tokens and to the context that is left. A reply that reaches either limit is cut off there, and a
tool call that was being written at that point is lost.

Everything you need is in this message: the task and the whole episode, turn by turn. The episode failed (the hidden
tests did not all pass). You are not shown the tests or their output. There is no environment: do not run commands or
read files, they are not available. You may use everything in the episode, including what happened after a turn, to
find the cause of the failure.

## What your answer is used for

You name at most one turn K. The same policy is then asked to produce turn K again, eight times, from exactly the
prefix it saw (the task and turns 1..K-1 with their outputs). Everything before K stays as it is in the episode;
everything from K on is produced anew by the policy, so a fault committed after K may or may not happen again. A
separate judge, who does not see your analysis, estimates for each of the eight replies the chance that the episode
passes if this policy continues from it. Training makes the replies with an above-average estimate more likely at
turn K, and the others less likely. Only turn K is trained.

The episode is used for training exactly when you give a key turn, list no prefix blockers, answer `alternative` and
`persistence` with `possible` or `likely`, and answer `rest` with `medium` or `high` (steps 4 and 5). Otherwise it is
left out. Leaving an episode out is as useful an answer as a turn: an episode trained at the wrong turn, or one whose
outcome the replies at K do not change, only adds noise.

## What makes a turn useful

A fault can be real and still be a poor place to train. The policy may repeat the same decision in every new reply,
repair the fault later without help, undo a good decision, or fail another requirement whatever it does at this turn.

Look for a decision whose consequences are likely to last until the end of the episode. A turn that merely carries
out a step the prefix had already settled usually offers little variation among new replies. A fault whose symptom
shows up in an output may prompt this policy to repair it. A fault that produces no symptom in the checks this policy
runs may stay. Use the episode to judge which applies.

A turn can also decide the outcome through what it uses up. When an episode ends because the turns, the time or the
context ran out, the turn that consumed the budget the remaining work needed may be the decision that made it fail,
although it broke no requirement itself. Treat such a turn like any other candidate: it is the cause only if the work
could still have been finished before it, could no longer be finished after it, and nothing else would have failed
the tests anyway. Only turn K is trained and everything from K on is produced anew, so count for a turn only what it
used up itself and what followed from it directly.

## Procedure

1. **Requirements.** List every condition the final state of the machine must meet for the task to count as done,
   taken from the task text: deliverables, exact paths and names, formats, values, behaviours on inputs the tests may
   supply. Give each an id (`R1`, `R2`, ...), a short quote of the task text it comes from, and its `status` at the
   end of this episode:
   - `met`: the episode's outputs show it holds in the final state;
   - `violated`: the episode shows it does not hold (quote the output or the command);
   - `not_done`: the deliverable or step is missing or unfinished at the end;
   - `unknown`: nothing in the episode shows whether it holds.
2. **Faults.** List the faulty decisions whose consequences still stand at the end of the episode. A fault has one of
   two effects (`effect`):
   - `requirement`: it leaves a requirement violated or not done. It can be an omission: the prefix showed what had
     to be done or looked at, and the agent did something else.
   - `budget`: one decision used up turns, time or context without advancing the task. Examples: a reply that runs
     to its limit without a command, a command that waits until its time limit, output that floods the context, a
     step that had just failed run again unchanged. Attempts that each change the hypothesis, the input or the
     implementation are ordinary work and not one fault, even when they pursue the same goal, meet similar errors
     and all fail.
     When such a behaviour occurs more than once, the later occurrences belong to the same fault only if the
     episode gives a concrete reason why a different reply at the first one would have prevented them, for example
     because they start from the state or the context that the first one left behind. Occurrences separated by
     ordinary work are separate faults, each with its own turn and cost.
   For each give
   - `turn`: the turn whose reply first committed the fault, not the turn where its symptom surfaced;
   - `requirements`: the ids it leaves violated or not done; for a `budget` fault, the ids whose work was still
     unfinished when the budget ran out;
   - `cost`: for a `budget` fault, what it used up: the time that passed and the context that went between the heading
     of its turn and the heading of the turn after it. The time covers the reply and the command. The context grows
     by what is kept of the reply and by the output, which can be much less than the reply generated (a tool call
     that was cut off is not kept). The last turn of an episode has no heading after it: give the tokens and seconds of the
     reply from its own heading and say what is not known. If later occurrences belong to the fault, give the cost of
     its first turn and the total separately, for example "this turn: about 150 s and 16,000 context tokens; with
     turns 12 and 13, which continued it: 3 turns, about 330 s and 45,000 context tokens". Use an empty string for a
     `requirement` fault;
   - `evidence`: for a `requirement` fault, `demonstrated` (an output in the episode directly shows the failure),
     `explicit` (no output shows it, but what the executed commands produced plainly contradicts the task text), or
     `inferred` (you conclude it from what the tests probably check). For a `budget` fault the headings show what
     was used up, but not that this kept the work from being finished. Use `demonstrated` only if the episode shows
     that as well: it ended from running out while the agent was carrying out a required step of a kind it had
     completed earlier in the episode. Use `inferred` when the claim rests on your estimate of how the remaining
     work would have gone;
   - `blocks`: `yes`, `probably` or `no`.
     - For a `requirement` fault: would the hidden tests fail because of this fault alone, if everything else were
       right?
     - For a `budget` fault: take the state of the work when the fault began as given, and use the episode header
       for how the episode ended. Three things must hold. (a) The episode ended because the turns, the time or the
       context ran out, with required work unfinished. (b) Before the fault, what was left of the budget was enough
       for this policy to finish that work: name the work that remained, the budget that ran out, and the pace at
       which the policy did comparable work earlier in the episode. (c) After the fault it was no longer enough,
       and it would have been enough had the turn cost what a productive turn of this policy costs.
       Answer `yes` if the episode shows all three. Answer `probably` if the episode supports each of them and one
       rests on an estimate. Otherwise answer `no`: the cost was small against what was left, hardly any budget
       was left when the fault began, the episode did not end from running out, or the work would not have been
       finished anyway. Having no evidence that the work could be finished is a reason for `no`, not for
       `probably`.
       Also answer `no` if a `requirement` fault committed before it would have failed the tests even with the
       budget saved. Count such a defect as repairable only if the episode gives a plausible route by which this
       policy would have found it and repaired it with the budget saved.
3. **Kind of failure.** Say which one of these explains the failed tests best (`failure_kind`):
   - `wrong_decision`: one identifiable decision left a requirement unmet, or used up the budget the remaining work
     needed, and a different decision at that turn could have avoided that obstacle;
   - `not_finished`: the deliverables were missing or incomplete at the end, and the unfinished work cannot
     reasonably be traced to one such decision (the agent ran out of turns, time or context through many steps of
     rewriting, debugging or exploring, none of which decides the outcome on its own; this includes a costly
     behaviour that occurred several times when no single fault, as step 2 defines one, used up what the remaining
     work needed);
   - `environment`: a tool, an installation, the sandbox or the tests themselves probably failed for a reason outside
     the agent's control;
   - `unstated`: every requirement you can derive from the task text is `met` or `unknown`, or the only suspects are
     conventions the task text leaves open, so the tests most likely checked something that could not be known;
   - `unclear`: you cannot tell which of the above it is; this includes the case that your main suspect is only
     `inferred` and another cause is about as likely.
   A `not_finished` episode may contain wrong decisions. Whether the rest of the task would have succeeded is not
   part of this step; judge that separately in step 5.
4. **The turn.** For `wrong_decision`, choose the fault most likely to explain the failure, whichever its effect.
   Prefer a fault with `blocks` = `yes` over one with `probably`, then prefer stronger evidence. Break a genuine tie
   by taking the earlier fault. If no fault has `blocks` = `yes` or `probably`, the kind is `not_finished` when the
   budget ran out with required work unfinished, and `unclear` otherwise.
   K is the turn whose reply first committed that fault.
   - If the same fault survived several rewrites, K is the first of these turns.
   - Do not move K earlier merely because the policy had more freedom then, and do not choose the turn where the
     symptom appeared, or a later check or submit, unless that is where the fault was committed.
   - For an omission, K is the first turn at which the prefix made the missing action or inspection identifiable and
     the agent chose to do something else. An output is part of the prefix only from the turn after the command that
     produced it.
   In `prefix_blockers`, list the turns of earlier faults that would still prevent a pass even if the decision at K
   were right. Leave out faults that the same correction at K would also remove. Do not move K to an earlier fault
   merely because it is on this list.
   For any other kind of failure, `key_turn` is null and `prefix_blockers` is empty.
5. **Three separate questions about K.** Answer each on its own; being sure of the cause does not answer them.
   - `alternative`: among eight replies from this prefix, is this policy likely to produce both a reply that leaves
     the obstacle in place and one that removes it, or that gives the policy a concrete reason and the means to
     remove it? `likely`, `possible` or `unlikely`. Merely postponing the same decision does not count. Go by what
     the prefix contains (was the decisive fact already shown, and had the agent noticed it?), by whether the
     reasoning before K had already settled the step, and by what the agent did at similar moments. For a `budget`
     fault, ask whether eight new replies are likely to differ materially in what they use up and in how far they
     advance the work. The logged reply is not one of the eight, and one costly reply does not show that the
     policy often produces one from this prefix; go by what in the prefix led to it.
   - `persistence`: would the difference made at K still be there when the episode ends? `likely`, `possible` or
     `unlikely`. It is lost in two ways: the policy later rewrites or reruns what a good reply got right, or the
     policy repairs on its own what a bad reply got wrong. An observable symptom leads to a repair only if this
     policy is likely to recognize what it means and to complete the repair; use its actual response to similar
     evidence in the episode. For a `budget` fault, compare how the episode is likely to go on after a reply of
     ordinary cost and after a costly one. The difference lasts if the budget saved is likely to go into finishing
     the work; it is lost to the extent that the policy would use it up without progress anyway. The same
     behaviour occurring again later in the episode is evidence of that, not proof.
   - `rest`: suppose turn K is done right (for a `budget` fault: a productive reply of ordinary cost). What else
     must still go right before the episode ends: requirements that are `violated`, `not_done` or `unknown` and
     are not settled by the decision at K, faults the agent committed after K in this episode (they may happen
     again), and the turns, time and context left after such a reply. List these in `rest_needs` and rate the
     chance that this policy gets all of them right: `high` (over 50%), `medium` (20% to 50%) or `low` (under
     20%). Consider only the obstacles that would remain if K were right. Do not default to `high`.

## Rules

- Quote the episode for every claim (short quotes, with turn numbers).
- `key_turn` is null or an integer between 1 and the last turn.
- Do not estimate pass chances for kinds of reply and do not write an example of a good reply. The judge works
  without your analysis.

## Output fields

- `requirements` (step 1: `id`, `text`, `quote`, `status`, `evidence`).
- `faults` (step 2: `turn`, `effect`, `decision`, `quote`, `requirements`, `cost`, `evidence`, `blocks`).
- `failure_kind`, `failure_kind_why` (step 3).
- `key_turn`, `main_cause` (one sentence: the fault and the requirement it breaks or kept the agent from finishing;
  empty if `key_turn` is null), `prefix_blockers` (step 4; a list of turns, usually empty).
- `alternative`, `alternative_why`, `persistence`, `persistence_why`, `rest`, `rest_needs` (step 5; for a null
  `key_turn` use `unlikely`, `unlikely`, `low`, and "no key turn" for the two reasons).

Reply with the JSON object described by the output schema and nothing else.
