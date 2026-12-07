"""Summarize results/episodes.jsonl into tables and figures.

  python analyze.py --results results
Outputs: summary.csv, summary.md (markdown table), by_level.csv, failures.csv, *.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COND_NAME = {"none": "C0 no feedback", "generic": "C1 generic", "specific": "C2 specific"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    out = Path(a.results)
    df = pd.DataFrame([json.loads(l) for l in open(out / "episodes.jsonl")])
    df["valid_rate"] = (df.calls - df.invalid) / df.calls
    df["recovery"] = df.recovered / df.steps_with_invalid.where(df.steps_with_invalid > 0)
    df["tokens"] = df.tokens_in + df.tokens_out
    keys = ["label", "condition", "retries"]

    per_seed = df.groupby(keys + ["seed"]).success.mean().reset_index()
    sr = per_seed.groupby(keys).success.agg(["mean", "std"]).reset_index()
    agg = df.groupby(keys).agg(valid_rate=("valid_rate", "mean"), recovery=("recovery", "mean"),
                               steps=("steps", "mean"), calls=("calls", "mean"),
                               tokens=("tokens", "mean"), episodes=("success", "size")).reset_index()
    summ = sr.merge(agg, on=keys).rename(columns={"mean": "success", "std": "success_std"})
    summ["_o"] = summ.condition.map({"none": 0, "generic": 1, "specific": 2})
    summ = summ.sort_values(["label", "_o", "retries"]).drop(columns="_o")
    summ.to_csv(out / "summary.csv", index=False)

    with open(out / "summary.md", "w") as f:
        f.write("| Model | Condition | R | Success rate | Valid-call rate | Recovery rate | Avg steps | Avg tokens/task |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for _, r in summ.iterrows():
            rec = "-" if pd.isna(r.recovery) else f"{r.recovery:.1%}"
            std = 0 if pd.isna(r.success_std) else r.success_std
            f.write(f"| {r.label} | {COND_NAME.get(r.condition, r.condition)} | {r.retries} | "
                    f"{r.success:.1%} ± {std:.1%} | {r.valid_rate:.1%} | {rec} | {r.steps:.1f} | {r.tokens:,.0f} |\n")

    lvl = df.groupby(keys + ["level"]).success.mean().unstack("level")
    lvl.columns = [f"level_{c}" for c in lvl.columns]
    lvl.to_csv(out / "by_level.csv")
    fail = df.groupby(keys).failure_reason.value_counts(normalize=True).unstack(fill_value=0)
    fail.to_csv(out / "failures.csv")
    kinds = {}
    for _, r in df.iterrows():
        k = (r.label, r.condition, r.retries)
        for kind, n in (r.error_kinds or {}).items():
            kinds.setdefault(k, {}).setdefault(kind, 0)
            kinds[k][kind] += n
    pd.DataFrame(kinds).T.fillna(0).astype(int).to_csv(out / "error_kinds.csv")
    per_task = df.groupby(keys + ["task"]).success.mean().unstack("task")
    per_task.to_csv(out / "per_task.csv")

    # Figure 1: success rate by condition (main grid = default retries, i.e. the most common R)
    main_r = df[df.condition != "none"].retries.mode()
    main_r = int(main_r.iloc[0]) if len(main_r) else 0
    grid = summ[(summ.condition == "none") | (summ.retries == main_r)]
    labels = list(dict.fromkeys(grid.label))
    conds = [c for c in ["none", "generic", "specific"] if c in set(grid.condition)]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    w = 0.8 / max(1, len(labels))
    for i, lab in enumerate(labels):
        g = grid[grid.label == lab].set_index("condition").reindex(conds)
        xs = [j + i * w for j in range(len(conds))]
        ax.bar(xs, g.success * 100, w, yerr=g.success_std.fillna(0) * 100, capsize=3, label=lab)
    ax.set_xticks([j + w * (len(labels) - 1) / 2 for j in range(len(conds))])
    ax.set_xticklabels([COND_NAME[c] for c in conds])
    ax.set_ylabel("Task success rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Model")
    ax.set_title(f"Task success by harness condition (R={main_r})")
    fig.tight_layout()
    fig.savefig(out / "fig_success_by_condition.png", dpi=200)

    # Figure 2: retry-budget sweep (if run)
    sweep = summ[summ.condition == "specific"]
    if sweep.retries.nunique() > 1:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for lab, g in sweep.groupby("label"):
            ax.errorbar(g.retries, g.success * 100, yerr=g.success_std.fillna(0) * 100, marker="o", capsize=3, label=lab)
        ax.set_xlabel("Max retries per step (R)")
        ax.set_ylabel("Task success rate (%)")
        ax.set_ylim(0, 100)
        ax.legend(title="Model")
        ax.set_title("Effect of retry budget (C2 specific feedback)")
        fig.tight_layout()
        fig.savefig(out / "fig_retry_sweep.png", dpi=200)

    # Figure 3: success by difficulty level
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    lv = lvl.reset_index()
    lv = lv[(lv.condition == "none") | (lv.retries == main_r)]
    names = [f"{r.label}\n{COND_NAME[r.condition].split()[0]}" for _, r in lv.iterrows()]
    lcols = [c for c in lv.columns if c.startswith("level_")]
    w = 0.8 / len(lcols)
    for i, c in enumerate(lcols):
        ax.bar([j + i * w for j in range(len(lv))], lv[c] * 100, w, label=c.replace("_", " "))
    ax.set_xticks([j + w * (len(lcols) - 1) / 2 for j in range(len(lv))])
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.set_title("Success by task difficulty")
    fig.tight_layout()
    fig.savefig(out / "fig_by_level.png", dpi=200)

    print(open(out / "summary.md").read())
    print("\nBy level:\n", lvl.round(2).to_string())
    print("\nFailure reasons:\n", fail.round(2).to_string())
    print("\nError kinds:\n", pd.read_csv(out / "error_kinds.csv", index_col=[0, 1, 2]).to_string())


if __name__ == "__main__":
    main()
