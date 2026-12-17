"""Summarize shell tool absence and deterministic exception transitions in saved traces."""
import json
import re
from collections import Counter
from pathlib import Path
from common import ROOT, get, put, now, run_path, progress, state

SOURCE = run_path("tbv2-completion-rollouts")
DEST = run_path("behavior-scale-tool")
MISSING = re.compile(r"^(?:(?:/bin/)?(?:ba)?sh):\s*(?:line \d+:\s*|\d+:\s*)?([\w./+-]+):\s*(?:command not found|not found)\s*$",re.M)
ERROR = re.compile(r"^(?:[A-Za-z.]+(?:Error|Exception):|E\s+(?:AssertionError|\w+Error):|FAILED(?:\s+tests?/|: )|(?:bash|sh): [^\n]+: command not found|(?:sed|cp|mv|cat|ls|grep): .*(?:No such file|invalid|unknown option|cannot))",re.M)
PARSER_FAILURE = re.compile(r"(?m)^ERROR: (?:Missing required fields|No valid JSON|Invalid JSON)")


def observation(step):
    return "\n".join(o["content"] for o in (step.get("observation") or {}).get("results",[])
                     if isinstance(o.get("content"),str))


def action(step):
    text = str(step.get("message","")).split("</think>")[-1]
    decoder = json.JSONDecoder()
    for opening in re.finditer(r"\{",text):
        try:
            obj,_ = decoder.raw_decode(text[opening.start():])
        except ValueError:
            continue
        if isinstance(obj,dict) and {"analysis","plan","commands"} <= obj.keys() and isinstance(obj["commands"],list):
            return obj
    return {}


def commands(step):
    return [cmd["keystrokes"].strip() for cmd in action(step).get("commands",[])
            if isinstance(cmd,dict) and isinstance(cmd.get("keystrokes"),str) and cmd["keystrokes"].strip()]


def error_lines(output):
    return list(dict.fromkeys(line.strip() for line in output.splitlines() if ERROR.match(line)))


def find_events(trial):
    events=[]
    for path in trial["raw_traces"]:
        steps = get(ROOT / path)["steps"]
        for i,step in enumerate(steps):
            if step.get("source") != "agent" or step.get("is_copied_context"):
                continue
            current = observation(step)
            errors = error_lines(current)
            if not errors or PARSER_FAILURE.search(current):
                continue
            missing = list(dict.fromkeys(m.group(1) for m in MISSING.finditer(current)))
            decisions=[]
            for later in steps[i+1:]:
                if later.get("source") != "agent" or later.get("is_copied_context"):
                    continue
                act = action(later)
                cmds = commands(later)
                out = observation(later)
                if not act or PARSER_FAILURE.search(out) or not (cmds or act.get("task_complete")):
                    continue
                decisions.append({"step":later["step_id"],"commands":cmds,
                                  "analysis":act.get("analysis","")[:550],
                                  "done":act.get("task_complete",False),"errors":error_lines(out),
                                  "output_tail":out[-420:]})
                if len(decisions)==3:
                    break
            events.append({"trial":trial["id"],"task":trial["task"],"trace":path,
                           "step":step["step_id"],"errors":errors,"missing_tools":missing,
                           "commands":commands(step),"decisions":decisions})
    return events


def main():
    assert (DEST/"run.json").is_file()
    state(DEST.name,"running","inspect_recorded_terminal_output")
    trials=get(SOURCE/"result.json")["trials"]
    events=[]
    for trial in trials:
        events.extend(find_events(trial))
    put(DEST/"machine-candidates.json",{"source":"tbv2-completion-rollouts","trials":len(trials),"events":events})
    progress(DEST.name,len(trials),len(trials),"terminal_errors_scanned",candidate_events=len(events))
    missing=[e for e in events if e["missing_tools"]]
    print("missing",len(missing),len({e["trial"] for e in missing}),len({e["task"] for e in missing}))
    print("all events",len(events),len({e["trial"] for e in events}),len({e["task"] for e in events}))
    for e in events:
        if e["missing_tools"] or (e["decisions"] and set(e["errors"]) & set(e["decisions"][0]["errors"])):
            print(e["trial"],e["step"],e["missing_tools"],e["errors"][-1][:100],
                [(n["step"],[(c.splitlines()[0])[:85] for c in n["commands"][:2]],n["errors"][-1:]) for n in e["decisions"][:1]])


if __name__=="__main__":
    main()
