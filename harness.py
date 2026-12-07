"""Minimal ReAct-style agent harness with schema validation and error-feedback retries.

Feedback conditions:
  none     (C0) no validation feedback: an invalid reply wastes the step
  generic  (C1) invalid reply -> generic "invalid, try again" message, up to R retries
  specific (C2) invalid reply -> the specific parser/schema errors, up to R retries
"""
import json
import re
import time

from pydantic import BaseModel, ConfigDict, ValidationError

from tools import TOOL_ARGS, Sandbox, SandboxError

SYSTEM_PROMPT = """You are a coding agent working inside a sandbox folder. Solve the task by calling tools, one tool per turn.

Tools:
- list_dir   args: {"path": str}                  list files in a folder ("." is the sandbox root)
- read_file  args: {"path": str}                  read a text file
- write_file args: {"path": str, "content": str}  create or overwrite a text file
- run_python args: {"path": str}                  run a Python file and see its output
- finish     args: {"answer": str}                call this when the task is complete

Reply with exactly ONE JSON object and nothing else, in this format:
{"thought": "<short reasoning>", "tool": "<tool name>", "args": {<arguments>}}

Rules: paths are relative to the sandbox. Inside JSON strings write newlines as \\n and escape double quotes as \\".
Example:
{"thought": "I should see which files exist.", "tool": "list_dir", "args": {"path": "."}}"""

GENERIC_FEEDBACK = "Your reply was not a valid tool call. Reply again with exactly one valid JSON object."
NO_ACTION_OBS = "No tool was executed because your reply was not a valid tool call."
KEEP_LAST_TURNS = 8  # context management: keep task + last N (assistant, observation) pairs


class Action(BaseModel):
    model_config = ConfigDict(extra="ignore")
    thought: str = ""
    tool: str
    args: dict


class HarnessError(Exception):
    def __init__(self, errors, kind):
        super().__init__("; ".join(errors))
        self.errors = errors
        self.kind = kind  # "parse" | "schema" | "tool" | "args" | "sandbox"


def extract_json(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    start = t.find("{")
    if start < 0:
        raise HarnessError(["no JSON object found in your reply"], "parse")
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError as e:
        raise HarnessError([f"invalid JSON: {e.msg} at line {e.lineno} column {e.colno}"], "parse")
    if not isinstance(obj, dict):
        raise HarnessError(["the reply must be a JSON object"], "parse")
    return obj


def parse_and_validate(text, sandbox):
    obj = extract_json(text)
    try:
        action = Action(**obj)
    except ValidationError as e:
        raise HarnessError([_fmt(err) for err in e.errors()], "schema")
    if action.tool not in TOOL_ARGS:
        raise HarnessError([f"unknown tool '{action.tool}'. Valid tools: {', '.join(TOOL_ARGS)}"], "tool")
    try:
        args = TOOL_ARGS[action.tool](**action.args)
    except ValidationError as e:
        raise HarnessError([f"args.{_fmt(err)}" for err in e.errors()], "args")
    if hasattr(args, "path"):
        try:
            sandbox.resolve(args.path)
        except SandboxError as e:
            raise HarnessError([str(e)], "sandbox")
    return action, args


def _fmt(err):
    loc = ".".join(str(x) for x in err["loc"]) or "(root)"
    msg = err["msg"]
    if err["type"] == "missing":
        msg = "field is required but missing"
    elif err["type"] == "extra_forbidden":
        msg = "unexpected field (not allowed)"
    return f"{loc}: {msg}"


def feedback_message(condition, err):
    if condition == "generic":
        return GENERIC_FEEDBACK
    lines = "\n".join(f"- {e}" for e in err.errors)
    return (f"Your reply was not a valid tool call:\n{lines}\n"
            "Reply again with exactly one valid JSON object in the required format.")


def build_context(messages):
    head, rest = messages[:2], messages[2:]
    keep = KEEP_LAST_TURNS * 2
    if len(rest) > keep:
        dropped = (len(rest) - keep) // 2
        # note goes into the task message so roles keep alternating
        task_msg = {"role": "user",
                    "content": head[1]["content"] + f"\n({dropped} earlier steps omitted to save space)"}
        return [head[0], task_msg] + rest[-keep:]
    return head + rest


def run_episode(llm, task, workdir, condition="specific", max_retries=2, max_steps=12, seed=0):
    """Run one task. Returns (record dict, trajectory list)."""
    sandbox = Sandbox(workdir)
    task.setup(sandbox.root)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Task: " + task.instruction}]
    retries_allowed = 0 if condition == "none" else max_retries
    st = dict(steps=0, calls=0, invalid=0, recovered=0, failed_steps=0, steps_with_invalid=0,
              tokens_in=0, tokens_out=0, finished=False, repeat_warnings=0)
    err_kinds = {}
    traj, last_actions = [], []
    t0 = time.time()
    for step in range(max_steps):
        st["steps"] += 1
        scratch, action, args, out = [], None, None, ""
        for attempt in range(retries_allowed + 1):
            out, nin, nout = llm.generate(build_context(messages) + scratch, seed=seed * 1000 + step * 10 + attempt)
            st["calls"] += 1
            st["tokens_in"] += nin
            st["tokens_out"] += nout
            try:
                action, args = parse_and_validate(out, sandbox)
                traj.append(dict(step=step, attempt=attempt, output=out, valid=True, tool=action.tool))
                break
            except HarnessError as e:
                st["invalid"] += 1
                err_kinds[e.kind] = err_kinds.get(e.kind, 0) + 1
                traj.append(dict(step=step, attempt=attempt, output=out, valid=False,
                                 error_kind=e.kind, errors=e.errors))
                if attempt < retries_allowed:
                    scratch += [{"role": "assistant", "content": out},
                                {"role": "user", "content": feedback_message(condition, e)}]
        had_invalid = any(not t["valid"] for t in traj if t["step"] == step)
        st["steps_with_invalid"] += int(had_invalid)
        if action is None:
            st["failed_steps"] += 1
            messages += [{"role": "assistant", "content": out},
                         {"role": "user", "content": "Observation: " + NO_ACTION_OBS}]
            continue
        if had_invalid:
            st["recovered"] += 1
        # failed attempts are not kept in the history: only the valid call is
        messages.append({"role": "assistant", "content": out})
        if action.tool == "finish":
            st["finished"] = True
            break
        obs = sandbox.execute(action.tool, args)
        key = json.dumps([action.tool, action.args], sort_keys=True)
        last_actions = (last_actions + [key])[-3:]
        if len(last_actions) == 3 and len(set(last_actions)) == 1:
            obs += "\nWarning: you repeated the same action 3 times. Try something different."
            st["repeat_warnings"] += 1
        traj[-1]["observation"] = obs
        messages.append({"role": "user", "content": "Observation:\n" + obs})

    success = bool(task.check(sandbox.root))
    if success:
        reason = "success"
    elif st["finished"]:
        reason = "wrong_result"
    elif st["failed_steps"] >= max(1, st["steps"] // 2):
        reason = "format_failures"
    else:
        reason = "step_limit"
    record = dict(task=task.id, level=task.level, condition=condition,
                  retries=retries_allowed, seed=seed, success=success, failure_reason=reason,
                  error_kinds=err_kinds, seconds=round(time.time() - t0, 1), **st)
    return record, traj
