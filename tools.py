"""Sandboxed tools and their argument schemas."""
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

MAX_OBS_CHARS = 1500
PY_TIMEOUT = 10


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListDirArgs(Strict):
    path: str = "."


class ReadFileArgs(Strict):
    path: str


class WriteFileArgs(Strict):
    path: str
    content: str


class RunPythonArgs(Strict):
    path: str


class FinishArgs(Strict):
    answer: str = ""


TOOL_ARGS = {
    "list_dir": ListDirArgs,
    "read_file": ReadFileArgs,
    "write_file": WriteFileArgs,
    "run_python": RunPythonArgs,
    "finish": FinishArgs,
}


class SandboxError(Exception):
    pass


class Sandbox:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise SandboxError(f"path '{rel}' is outside the sandbox")
        return p

    def execute(self, tool, args):
        """Run a validated tool call and return the observation string."""
        try:
            if tool == "list_dir":
                p = self.resolve(args.path)
                if not p.is_dir():
                    return f"Error: '{args.path}' is not a directory"
                items = sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())
                return "\n".join(items) if items else "(empty directory)"
            if tool == "read_file":
                p = self.resolve(args.path)
                if not p.is_file():
                    return f"Error: file '{args.path}' does not exist"
                return truncate(p.read_text(errors="replace"))
            if tool == "write_file":
                p = self.resolve(args.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(args.content)
                return f"Wrote {len(args.content)} characters to {args.path}"
            if tool == "run_python":
                p = self.resolve(args.path)
                if not p.is_file():
                    return f"Error: file '{args.path}' does not exist"
                try:
                    r = subprocess.run([sys.executable, "-B", p.name], cwd=p.parent,
                                       capture_output=True, text=True, timeout=PY_TIMEOUT)
                except subprocess.TimeoutExpired:
                    return f"Error: timed out after {PY_TIMEOUT}s"
                out = (r.stdout + r.stderr).strip() or "(no output)"
                return truncate(f"exit code {r.returncode}\n{out}")
            if tool == "finish":
                return "Finished."
        except SandboxError as e:
            return f"Error: {e}"
        except Exception as e:  # tool errors are observations, not crashes
            return f"Error: {type(e).__name__}: {e}"
        return f"Error: unknown tool {tool}"


def truncate(s, limit=MAX_OBS_CHARS):
    if len(s) <= limit:
        return s
    head, tail = int(limit * 0.7), int(limit * 0.25)
    return s[:head] + f"\n...[truncated {len(s) - head - tail} chars]...\n" + s[-tail:]
