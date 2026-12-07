"""Offline sanity checks (no GPU needed):  python test_harness.py"""
import shutil
import tempfile

from harness import HarnessError, parse_and_validate, run_episode
from llm import MockModel
from tasks import TASKS
from tools import Sandbox

GOLD = {
    "t01_hello": {"hello.txt": "hello world"},
    "t02_sum": {"sum.txt": "100"},
    "t03_count_csv": {"count.txt": "3"},
    "t04_fizzbuzz": {"fizzbuzz.py": "for i in range(1, 16):\n    print('FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else i)\n"},
    "t05_config_port": {"port.txt": "8421"},
    "t06_is_prime": {"utils.py": "def is_prime(n):\n    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))\n"},
    "t07_top_score": {"top.txt": "bob"},
    "t08_reverse_words": {"text_utils.py": "def reverse_words(s):\n    return ' '.join(s.split()[::-1])\n"},
    "t09_merge": {"merged.txt": "apple\nbanana\nfig\nkiwi\npear\n"},
    "t10_stats": {"stats.py": "def mean(xs):\n    return sum(xs) / len(xs)\n\ndef median(xs):\n    s = sorted(xs); n = len(s)\n    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2\n"},
    "t11_fix_factorial": {"factorial.py": "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n"},
    "t12_fix_sort": {"sorting.py": "def bubble_sort(a):\n    return sorted(a)\n"},
    "t13_fix_wordcount": {"word_count.py": "def count_words(text):\n    d = {}\n    for w in text.lower().split():\n        w = w.strip('.,!?')\n        if w:\n            d[w] = d.get(w, 0) + 1\n    return d\n"},
    "t14_fix_palindrome": {"palindrome.py": "def is_palindrome(s):\n    t = s.replace(' ', '').lower()\n    return t == t[::-1]\n"},
    "t15_fix_fib": {"fib.py": "def fib(n):\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n"},
}


def test_checkers():
    for t in TASKS:
        wd = tempfile.mkdtemp()
        try:
            t.setup(wd)
            assert not t.check(wd), f"{t.id}: checker passes before solving"
            for k, v in GOLD[t.id].items():
                open(f"{wd}/{k}", "w").write(v)
            assert t.check(wd), f"{t.id}: checker fails on gold solution"
        finally:
            shutil.rmtree(wd)
    print(f"checkers OK ({len(TASKS)} tasks)")


def test_validation():
    sb = Sandbox(tempfile.mkdtemp())
    good = '```json\n{"thought": "t", "tool": "write_file", "args": {"path": "a.txt", "content": "x"}}\n```'
    parse_and_validate(good, sb)
    bad = {
        '{"tool": "read_file", "args": {"path": "a.txt"': "parse",
        '{"thought": "t", "tool": "ls", "args": {}}': "tool",
        '{"thought": "t", "tool": "read_file", "args": {"file": "a"}}': "args",
        '{"thought": "t", "tool": "read_file", "args": {"path": "../x"}}': "sandbox",
        '{"thought": "t", "args": {}}': "schema",
        "no json here": "parse",
    }
    for text, kind in bad.items():
        try:
            parse_and_validate(text, sb)
            raise AssertionError(f"accepted: {text}")
        except HarnessError as e:
            assert e.kind == kind, (text, e.kind, e.errors)
            print(f"  {kind:8s} -> {e.errors[0]}")
    print("validation OK")


def test_episodes():
    llm = MockModel()
    for cond in ["none", "generic", "specific"]:
        wd = tempfile.mkdtemp()
        rec, traj = run_episode(llm, TASKS[1], wd, condition=cond, max_retries=2, max_steps=6, seed=3)
        shutil.rmtree(wd)
        assert rec["calls"] >= rec["steps"]
        print(f"  {cond:8s} steps={rec['steps']} calls={rec['calls']} invalid={rec['invalid']} "
              f"recovered={rec['recovered']} failed_steps={rec['failed_steps']} reason={rec['failure_reason']}")
    print("episodes OK")


if __name__ == "__main__":
    test_checkers()
    test_validation()
    test_episodes()
