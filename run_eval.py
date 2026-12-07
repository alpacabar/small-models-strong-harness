"""Run the task suite under one or more harness conditions.

Example:
  python run_eval.py --label base --conditions none,generic,specific --retries 2 --seeds 0,1,2
  python run_eval.py --label lora --adapter adapters/lora --conditions none,generic,specific
Results are appended to results/episodes.jsonl (finished runs are skipped, so it can resume).
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from harness import run_episode
from tasks import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter")
    ap.add_argument("--label", required=True, help="name of this model setting, e.g. base or lora")
    ap.add_argument("--conditions", default="none,generic,specific")
    ap.add_argument("--retries", default="2", help="comma list, e.g. 0,1,2,3 (ignored for 'none')")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tasks", default="all", help="comma list of task ids or 'all'")
    ap.add_argument("--max_steps", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true", help="use the mock model (no GPU, for testing)")
    a = ap.parse_args()

    if a.mock:
        from llm import MockModel
        llm = MockModel()
    else:
        from llm import HFModel
        llm = HFModel(a.model, adapter=a.adapter, temperature=a.temperature)

    out = Path(a.out)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    ep_file = out / "episodes.jsonl"
    done = set()
    if ep_file.exists():
        for line in ep_file.read_text().splitlines():
            r = json.loads(line)
            done.add((r["label"], r["condition"], r["retries"], r["seed"], r["task"]))

    tasks = TASKS if a.tasks == "all" else [t for t in TASKS if t.id in a.tasks.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    retries_list = [int(r) for r in a.retries.split(",")]
    for cond in a.conditions.split(","):
        for R in ([0] if cond == "none" else retries_list):
            for seed in seeds:
                for task in tasks:
                    key = (a.label, cond, R, seed, task.id)
                    if key in done:
                        continue
                    wd = tempfile.mkdtemp(prefix="sbx_")
                    try:
                        rec, traj = run_episode(llm, task, wd, condition=cond, max_retries=R,
                                                max_steps=a.max_steps, seed=seed)
                    finally:
                        shutil.rmtree(wd, ignore_errors=True)
                    rec["label"] = a.label
                    with open(ep_file, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    name = f"{a.label}_{cond}_r{R}_s{seed}_{task.id}.json"
                    (out / "traj" / name).write_text(json.dumps(traj, indent=1))
                    print(f"[{a.label} {cond} R={R} seed={seed}] {task.id}: "
                          f"{'OK  ' if rec['success'] else 'FAIL'} steps={rec['steps']} "
                          f"invalid={rec['invalid']} ({rec['failure_reason']})", flush=True)


if __name__ == "__main__":
    main()
