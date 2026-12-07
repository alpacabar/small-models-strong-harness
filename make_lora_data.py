"""Generate LoRA training data: gold (oracle) agent trajectories on TRAINING tasks.

The training tasks are generated from templates that are disjoint from the 15 evaluation
tasks (different functions, bugs, files and phrasing). Each gold action is executed in a
real sandbox, so observations in the data are real tool outputs in the exact harness format.

  python make_lora_data.py --n 400 --out data/lora_train.jsonl
"""
import argparse
import json
import random
import shutil
import tempfile

from harness import SYSTEM_PROMPT
from tools import TOOL_ARGS, Sandbox

WORDS = "river cloud stone maple quiet orange silver garden window rocket violet amber falcon harbor lemon".split()


def act(thought, tool, **args):
    return {"thought": thought, "tool": tool, "args": args}


# ---------- function-writing pool (none of these appear in the eval set) ----------
FUNCS = [
    ("square", "x", "def square(x):\n    return x * x\n", [("3", 9), ("-4", 16)]),
    ("is_even", "n", "def is_even(n):\n    return n % 2 == 0\n", [("4", True), ("7", False)]),
    ("count_vowels", "s", "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n", [("'banana'", 3), ("'sky'", 0)]),
    ("c_to_f", "c", "def c_to_f(c):\n    return c * 9 / 5 + 32\n", [("100", 212.0), ("0", 32.0)]),
    ("max_of_list", "xs", "def max_of_list(xs):\n    best = xs[0]\n    for x in xs[1:]:\n        if x > best:\n            best = x\n    return best\n", [("[3, 9, 2]", 9), ("[-5, -1]", -1)]),
    ("capitalize_words", "s", "def capitalize_words(s):\n    return ' '.join(w.capitalize() for w in s.split())\n", [("'hello there'", "Hello There")]),
    ("sum_digits", "n", "def sum_digits(n):\n    return sum(int(d) for d in str(abs(n)))\n", [("123", 6), ("907", 16)]),
    ("is_leap_year", "y", "def is_leap_year(y):\n    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)\n", [("2000", True), ("1900", False), ("2024", True)]),
    ("clamp", "x, lo, hi", "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n", [("5, 0, 3", 3), ("-2, 0, 3", 0)]),
    ("unique_sorted", "xs", "def unique_sorted(xs):\n    return sorted(set(xs))\n", [("[3, 1, 3, 2]", [1, 2, 3])]),
    ("char_freq", "s", "def char_freq(s):\n    d = {}\n    for c in s:\n        d[c] = d.get(c, 0) + 1\n    return d\n", [("'aab'", {"a": 2, "b": 1})]),
    ("gcd", "a, b", "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n", [("12, 18", 6), ("7, 5", 1)]),
]
MODULES = ["helpers", "mathlib", "funcs", "tools_lib", "mylib", "core"]

# ---------- debugging pool (different bugs from the eval set) ----------
BUGS = [
    ("average", "xs", "def average(xs):\n    return sum(xs) / (len(xs) - 1)\n", "def average(xs):\n    return sum(xs) / len(xs)\n",
     [("[2, 4, 6]", 4.0), ("[5]", 5.0)], "the average of a list"),
    ("last_item", "xs", "def last_item(xs):\n    return xs[len(xs)]\n", "def last_item(xs):\n    return xs[-1]\n",
     [("[1, 2, 3]", 3), ("['a']", "a")], "the last item of a list"),
    ("count_evens", "xs", "def count_evens(xs):\n    return sum(1 for x in xs if x % 2 == 1)\n", "def count_evens(xs):\n    return sum(1 for x in xs if x % 2 == 0)\n",
     [("[1, 2, 4]", 2), ("[]", 0)], "how many even numbers are in a list"),
    ("join_words", "ws", "def join_words(ws):\n    return ','.join(ws)\n", "def join_words(ws):\n    return ' '.join(ws)\n",
     [("['a', 'b']", "a b"), ("['hi']", "hi")], "the words joined with single spaces"),
    ("power", "b, e", "def power(b, e):\n    r = 1\n    for _ in range(e - 1):\n        r *= b\n    return r\n", "def power(b, e):\n    r = 1\n    for _ in range(e):\n        r *= b\n    return r\n",
     [("2, 3", 8), ("5, 0", 1)], "b raised to the power e"),
    ("abs_diff", "a, b", "def abs_diff(a, b):\n    return a - b\n", "def abs_diff(a, b):\n    return abs(a - b)\n",
     [("3, 8", 5), ("8, 3", 5)], "the absolute difference of a and b"),
    ("remove_negatives", "xs", "def remove_negatives(xs):\n    return [x for x in xs if x < 0]\n", "def remove_negatives(xs):\n    return [x for x in xs if x >= 0]\n",
     [("[-1, 2, -3, 4]", [2, 4]), ("[0]", [0])], "the list without negative numbers"),
    ("starts_with_vowel", "s", "def starts_with_vowel(s):\n    return s[0] in 'aeiou'\n", "def starts_with_vowel(s):\n    return s[0].lower() in 'aeiou'\n",
     [("'Apple'", True), ("'tree'", False)], "whether the word starts with a vowel (any case)"),
]


def check_script(module, func, cases):
    lines = [f"from {module} import {func}", "ok = True"]
    for args, exp in cases:
        lines.append(f"r = {func}({args})")
        lines.append(f"if r != {exp!r}:\n    ok = False\n    print('FAIL: {func}({args}) =', repr(r))")
    lines.append("print('ALL TESTS PASSED' if ok else 'SOME TESTS FAILED')")
    return "\n".join(lines) + "\n"


def make_task(rng):
    kind = rng.choice(["write_text", "numbers", "json_key", "count_files", "function", "function", "debug", "debug"])
    if kind == "write_text":
        fname = rng.choice(["note", "greeting", "message", "out", "label"]) + ".txt"
        phrase = " ".join(rng.sample(WORDS, rng.randint(2, 4)))
        instr = rng.choice([f"Create a file named {fname} that contains exactly the text: {phrase}",
                            f"Write the text '{phrase}' into a new file called {fname}."])
        actions = [act(f"I just need to write the text to {fname}.", "write_file", path=fname, content=phrase),
                   act("The file is written, so the task is complete.", "finish", answer=f"Created {fname}")]
        return instr, {}, actions
    if kind == "numbers":
        nums = [rng.randint(1, 60) for _ in range(rng.randint(4, 7))]
        op, val = rng.choice([("largest", max(nums)), ("smallest", min(nums)), ("count of numbers", len(nums))])
        src, dst = rng.choice(["values.txt", "nums.txt", "input.txt"]), rng.choice(["result.txt", "answer.txt"])
        instr = f"The file {src} has one integer per line. Write the {op} (just the number) to {dst}."
        actions = [act(f"First I read {src} to see the numbers.", "read_file", path=src),
                   act(f"The {op} is {val}. I will write it to {dst}.", "write_file", path=dst, content=str(val)),
                   act("Done.", "finish", answer=str(val))]
        return instr, {src: "\n".join(map(str, nums)) + "\n"}, actions
    if kind == "json_key":
        cfg = {"name": rng.choice(WORDS), "version": f"{rng.randint(1, 9)}.{rng.randint(0, 9)}",
               "workers": rng.randint(2, 32), "timeout": rng.randint(5, 120)}
        key = rng.choice(["name", "version", "workers", "timeout"])
        src, dst = rng.choice(["settings.json", "app.json"]), f"{key}.txt"
        instr = f"Read {src} and write the value of \"{key}\" (just the value) to {dst}."
        actions = [act(f"I need to read {src} first.", "read_file", path=src),
                   act(f"The value of {key} is {cfg[key]}.", "write_file", path=dst, content=str(cfg[key])),
                   act("The value is saved.", "finish", answer=str(cfg[key]))]
        return instr, {src: json.dumps(cfg, indent=2)}, actions
    if kind == "count_files":
        ext = rng.choice([".txt", ".json", ".py"])
        exts = [ext] * rng.randint(1, 4) + rng.sample([".md", ".log", ".dat", ".cfg"], 2)
        files = {f"{rng.choice(WORDS)}{i}{e}": "x\n" for i, e in enumerate(exts)}
        n = sum(1 for f in files if f.endswith(ext))
        dst = rng.choice(["count.txt", "n_files.txt", "total.txt"])
        instr = f"Count how many {ext} files are in the sandbox root and write the count (just the number) to {dst}."
        actions = [act("I will list the files in the sandbox root.", "list_dir", path="."),
                   act(f"There are {n} {ext} files.", "write_file", path=dst, content=str(n)),
                   act("Done.", "finish", answer=str(n))]
        return instr, files, actions
    if kind == "function":
        name, params, code, cases = rng.choice(FUNCS)
        mod = rng.choice(MODULES)
        instr = f"Create {mod}.py with a function {name}({params}) that works as follows: " + \
                "; ".join(f"{name}({a}) returns {e!r}" for a, e in cases) + ". Test it before finishing."
        test = f"check_{name}.py"
        actions = [act(f"I will write {name} in {mod}.py.", "write_file", path=f"{mod}.py", content=code),
                   act("Now I write a small script to test it.", "write_file", path=test, content=check_script(mod, name, cases)),
                   act("Let me run the test script.", "run_python", path=test),
                   act("All tests passed, so the function is correct.", "finish", answer=f"{name} implemented in {mod}.py")]
        return instr, {}, actions
    name, params, buggy, fixed, cases, desc = rng.choice(BUGS)
    mod = rng.choice(MODULES)
    test = f"test_{mod}.py"
    instr = f"{mod}.py has a bug: {name}({params}) should return {desc}. Run {test}, then fix {mod}.py so all tests pass. Do not modify the test file."
    actions = [act(f"I will run {test} to see the failures.", "run_python", path=test),
               act(f"Let me read {mod}.py to find the bug.", "read_file", path=f"{mod}.py"),
               act(f"I found the bug in {name}. I will write the fixed version.", "write_file", path=f"{mod}.py", content=fixed),
               act("Run the tests again to confirm the fix.", "run_python", path=test),
               act("All tests pass now.", "finish", answer=f"Fixed {name}")]
    return instr, {f"{mod}.py": buggy, test: check_script(mod, name, cases)}, actions


def rollout(instr, files, actions):
    wd = tempfile.mkdtemp(prefix="gold_")
    try:
        sb = Sandbox(wd)
        for k, v in files.items():
            (sb.root / k).write_text(v)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Task: " + instr}]
        for a in actions:
            msgs.append({"role": "assistant", "content": json.dumps(a)})
            if a["tool"] == "finish":
                break
            obs = sb.execute(a["tool"], TOOL_ARGS[a["tool"]](**a["args"]))
            if obs.startswith("Error") or "SOME TESTS FAILED" in obs and a is actions[-2]:
                raise RuntimeError(f"gold trajectory broke: {obs}")
            msgs.append({"role": "user", "content": "Observation:\n" + obs})
        return msgs
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="data/lora_train.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for _ in range(a.n):
            f.write(json.dumps({"messages": rollout(*make_task(rng))}) + "\n")
    print(f"wrote {a.n} trajectories to {a.out}")


if __name__ == "__main__":
    main()
