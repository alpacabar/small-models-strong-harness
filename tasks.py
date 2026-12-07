"""Evaluation task suite: 15 tasks in 3 difficulty levels, each with an automatic checker.

Checkers never trust files the agent could edit (e.g. test files): they import the
agent's code in a fresh subprocess and test it directly.
"""
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict


@dataclass
class Task:
    id: str
    level: int
    instruction: str
    files: Dict[str, str] = field(default_factory=dict)
    check: Callable = None

    def setup(self, root):
        for name, content in self.files.items():
            p = Path(root) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)


def read(root, name):
    p = Path(root) / name
    return p.read_text().strip() if p.is_file() else None


def py_true(root, code, timeout=10):
    """Run `code` in the sandbox dir; success iff it prints OK."""
    try:
        r = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return r.stdout.strip().endswith("OK")


def run_out(root, script, timeout=10):
    if not (Path(root) / script).is_file():
        return None
    try:
        r = subprocess.run([sys.executable, "-B", script], cwd=root, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout


FIZZ = "\n".join("FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 else "Buzz" if i % 5 == 0 else str(i)
                 for i in range(1, 16))


def test_file(module, func, cases):
    lines = [f"from {module} import {func}", "ok = True"]
    for args, exp in cases:
        lines.append(f"r = {func}({args})")
        lines.append(f"if r != {exp!r}:\n    ok = False\n    print('FAIL: {func}({args}) =', repr(r), 'expected {exp!r}')")
    lines.append("print('ALL TESTS PASSED' if ok else 'SOME TESTS FAILED')")
    return "\n".join(lines) + "\n"


def check_func(module, func, cases):
    tests = "; ".join(f"assert {func}({a}) == {e!r}" for a, e in cases)
    return lambda root: py_true(root, f"from {module} import {func}; {tests}; print('OK')")


TASKS = [
    # ---------------- Level 1: one or two tools ----------------
    Task("t01_hello", 1, "Create a file named hello.txt that contains exactly the text: hello world",
         check=lambda r: read(r, "hello.txt") == "hello world"),
    Task("t02_sum", 1, "The file numbers.txt has one integer per line. Write their sum (just the number) to sum.txt.",
         files={"numbers.txt": "12\n7\n30\n5\n46\n"},
         check=lambda r: read(r, "sum.txt") == "100"),
    Task("t03_count_csv", 1, "Count how many .csv files are in the sandbox root and write the count (just the number) to count.txt.",
         files={"a.csv": "x\n", "b.csv": "y\n", "c.txt": "z\n", "d.csv": "w\n", "notes.md": "# notes\n"},
         check=lambda r: read(r, "count.txt") == "3"),
    Task("t04_fizzbuzz", 1, "Write fizzbuzz.py that prints the numbers 1 to 15, one per line, but prints Fizz for multiples of 3, Buzz for multiples of 5 and FizzBuzz for multiples of both.",
         check=lambda r: (run_out(r, "fizzbuzz.py") or "").strip() == FIZZ),
    Task("t05_config_port", 1, "Read config.json and write the value of \"port\" (just the number) to port.txt.",
         files={"config.json": json.dumps({"host": "localhost", "port": 8421, "debug": True}, indent=2)},
         check=lambda r: read(r, "port.txt") == "8421"),
    # ---------------- Level 2: multi-step ----------------
    Task("t06_is_prime", 2, "Create utils.py with a function is_prime(n) that returns True if n is a prime number and False otherwise (0 and 1 are not prime). Test it before finishing.",
         check=check_func("utils", "is_prime", [("0", False), ("1", False), ("2", True), ("3", True), ("4", False),
                                               ("17", True), ("18", False), ("97", True)])),
    Task("t07_top_score", 2, "data.csv contains names and scores. Write the name of the person with the highest score (just the name) to top.txt.",
         files={"data.csv": "name,score\nalice,82\nbob,95\nchen,77\ndana,91\n"},
         check=lambda r: read(r, "top.txt") == "bob"),
    Task("t08_reverse_words", 2, "Create text_utils.py with a function reverse_words(s) that returns the words of s in reverse order, separated by single spaces. Example: reverse_words('hello big world') returns 'world big hello'.",
         check=check_func("text_utils", "reverse_words", [("'hello big world'", "world big hello"), ("'one'", "one"),
                                                         ("'a b c d'", "d c b a")])),
    Task("t09_merge", 2, "Merge the lines of a.txt and b.txt, remove duplicates, sort them alphabetically and write the result to merged.txt, one item per line.",
         files={"a.txt": "pear\napple\nkiwi\n", "b.txt": "banana\napple\nfig\n"},
         check=lambda r: (read(r, "merged.txt") or "").split() == ["apple", "banana", "fig", "kiwi", "pear"]),
    Task("t10_stats", 2, "Create stats.py with two functions: mean(xs) returning the average of a list of numbers, and median(xs) returning the median (for an even number of items, the average of the two middle values).",
         check=lambda r: py_true(r, "from stats import mean, median; assert mean([1,2,3,4]) == 2.5; "
                                    "assert median([3,1,2]) == 2; assert median([4,1,3,2]) == 2.5; print('OK')")),
    # ---------------- Level 3: debugging ----------------
    Task("t11_fix_factorial", 3, "factorial.py has a bug. Run test_factorial.py, then fix factorial.py so all tests pass. Do not modify the test file.",
         files={"factorial.py": "def factorial(n):\n    result = 1\n    for i in range(1, n):\n        result *= i\n    return result\n",
                "test_factorial.py": test_file("factorial", "factorial", [("0", 1), ("1", 1), ("5", 120), ("6", 720)])},
         check=check_func("factorial", "factorial", [("0", 1), ("1", 1), ("5", 120), ("7", 5040)])),
    Task("t12_fix_sort", 3, "sorting.py has a bug: bubble_sort should return the list sorted in ascending order. Run test_sorting.py, then fix sorting.py so all tests pass. Do not modify the test file.",
         files={"sorting.py": "def bubble_sort(a):\n    a = list(a)\n    for i in range(len(a)):\n        for j in range(len(a) - 1 - i):\n            if a[j] < a[j + 1]:\n                a[j], a[j + 1] = a[j + 1], a[j]\n    return a\n",
                "test_sorting.py": test_file("sorting", "bubble_sort", [("[3, 1, 2]", [1, 2, 3]), ("[5, 4, 3, 2, 1]", [1, 2, 3, 4, 5]), ("[]", [])])},
         check=check_func("sorting", "bubble_sort", [("[3, 1, 2]", [1, 2, 3]), ("[9, -1, 4, 4]", [-1, 4, 4, 9]), ("[]", [])])),
    Task("t13_fix_wordcount", 3, "word_count.py has a bug: count_words(text) should count words case-insensitively and ignore the punctuation . , ! ?. Run test_word_count.py, then fix word_count.py so all tests pass. Do not modify the test file.",
         files={"word_count.py": "def count_words(text):\n    counts = {}\n    for w in text.split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n",
                "test_word_count.py": test_file("word_count", "count_words", [("'The cat and the hat.'", {"the": 2, "cat": 1, "and": 1, "hat": 1}),
                                                                             ("'Hi! hi, HI?'", {"hi": 3})])},
         check=check_func("word_count", "count_words", [("'The cat and the hat.'", {"the": 2, "cat": 1, "and": 1, "hat": 1}),
                                                        ("'Go, go. GO!'", {"go": 3})])),
    Task("t14_fix_palindrome", 3, "palindrome.py has a bug: is_palindrome(s) should ignore spaces and letter case. Run test_palindrome.py, then fix palindrome.py so all tests pass. Do not modify the test file.",
         files={"palindrome.py": "def is_palindrome(s):\n    return s == s[::-1]\n",
                "test_palindrome.py": test_file("palindrome", "is_palindrome", [("'Never odd or even'", True), ("'hello'", False), ("'Racecar'", True)])},
         check=check_func("palindrome", "is_palindrome", [("'Never odd or even'", True), ("'hello'", False),
                                                          ("'Step on no pets'", True), ("'ab'", False)])),
    Task("t15_fix_fib", 3, "fib.py has a bug: fib(n) should return the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1. Run test_fib.py, then fix fib.py so all tests pass. Do not modify the test file.",
         files={"fib.py": "def fib(n):\n    if n <= 1:\n        return 1\n    return fib(n - 1) + fib(n - 2)\n",
                "test_fib.py": test_file("fib", "fib", [("0", 0), ("1", 1), ("2", 1), ("10", 55)])},
         check=check_func("fib", "fib", [("0", 0), ("1", 1), ("10", 55), ("12", 144)])),
]

TASKS_BY_ID = {t.id: t for t in TASKS}
