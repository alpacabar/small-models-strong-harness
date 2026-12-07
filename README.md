# Small Models, Strong Harness?

**Schema-validated error feedback vs. LoRA fine-tuning for a small tool-using LLM agent**

A minimal ReAct-style agent written from scratch (no agent framework) that solves coding and file tasks in a sandbox. It compares two ways of making a small open model (Qwen2.5-1.5B-Instruct) a more reliable agent:

1. **Change the harness**: validate every tool call against a schema and, when it is invalid, feed the error back and let the model retry.
2. **Change the model**: LoRA fine-tuning on gold tool-call trajectories.

<p align="center"><img src="docs/architecture.png" width="760"></p>

## Key results

540 episodes on a single RTX 2080 Ti (15 tasks × 3 seeds, Qwen2.5-1.5B-Instruct, temperature 0.7).

| Model | Harness condition | Success rate | Valid-call rate | Tokens / task |
|---|---|---|---|---|
| Base | C0: no feedback | 22.2 ± 10.2% | 87.6% | 3,075 |
| Base | C1: generic feedback, R=2 | 22.2 ± 10.2% | 93.4% | 3,211 |
| Base | C2: specific feedback, R=2 | 24.4 ± 13.9% | 91.4% | 3,778 |
| **LoRA** | C0: no feedback | **62.2 ± 3.8%** | **99.1%** | **2,021** |
| LoRA | C1: generic feedback, R=2 | 62.2 ± 3.8% | 99.2% | 2,063 |
| LoRA | C2: specific feedback, R=2 | 62.2 ± 3.8% | 99.1% | 2,013 |

- **The harness fixes format, not reasoning.** Retries raise the valid-call rate and remove episodes lost to format failures (9% → 0%), but success barely moves: 69–73% of base-model episodes end with valid calls and a *wrong result*.
- **LoRA nearly triples success** (22.2% → 62.2%), solves debugging tasks the base model never solves (0% → 40%) and uses 34% fewer tokens, after training on only 400 synthetic trajectories (~44 min).
- **More retries add cost, not success.** One retry per step is the sweet spot; R=2–3 adds 20–28% tokens with no gain.
- **Combined:** after fine-tuning the model makes almost no format errors, so the harness has nothing left to fix (no gain, no cost).

| Success by condition | How episodes end |
|---|---|
| <img src="docs/success_by_condition.png" width="400"> | <img src="docs/failure_reasons.png" width="400"> |
| **Success by difficulty** | **Retry budget** |
| <img src="docs/success_by_level.png" width="400"> | <img src="docs/retry_sweep.png" width="400"> |

## How it works

**Agent loop.** At each step the model replies with one JSON object `{"thought": ..., "tool": ..., "args": {...}}`. The harness parses and validates it, runs the tool in a sandbox and appends the observation. The episode stops at `finish` or after 12 steps, and an automatic checker decides success from the final sandbox state.

**Tools:** `list_dir`, `read_file`, `write_file`, `run_python`, `finish`.

**Validation.** Code fences are stripped, the first JSON object is decoded, then checked against Pydantic schemas (`extra="forbid"`, so misspelled arguments are rejected), and every path must resolve inside the sandbox. Errors are classified as `parse`, `schema`, `tool`, `args` or `sandbox`.

**Feedback conditions**
- **C0 none**: an invalid reply wastes the step.
- **C1 generic**: "not a valid tool call, try again", up to R retries.
- **C2 specific**: the exact errors, e.g. `args.path: field is required but missing`, up to R retries.

Failed attempts are dropped from the history once a valid call is found.

**Robustness details**
- Each episode runs in a fresh temp dir, with a 10 s subprocess timeout.
- `python -B` everywhere: without it, Python's bytecode cache can serve the *old* module after the agent rewrites a file of the same size within the same second.
- Checkers never trust agent-editable test files; they import the agent's code in a fresh process.
- Observations are truncated (head + tail), only the last 8 turns are kept, and repeated actions trigger a warning.
- Seeds are derived from (seed, step, attempt), so conditions are paired comparisons.

**LoRA.** `make_lora_data.py` generates 400 gold trajectories (1,427 assistant turns) from six task templates that are **disjoint from the evaluation tasks**, executing every gold action in a real sandbox. `train_lora.py` trains r=16, α=32 adapters on all attention and MLP projections, with the loss on assistant tokens only. It uses bf16 on Ampere+ GPUs and falls back to fp16 with fp32 LoRA weights on older GPUs.

## Task suite

| Level | Tasks |
|---|---|
| 1: one or two tools | hello, sum, count_csv, fizzbuzz, config_port |
| 2: multi-step | is_prime, top_score, reverse_words, merge, stats |
| 3: debugging | fix factorial, bubble sort, word count, palindrome, fibonacci |

## Run it

```bash
pip install -r requirements.txt
python test_harness.py                             # offline tests, no GPU
python run_eval.py --mock --label test --seeds 0   # harness smoke test with a random mock model
bash run_all.sh                                    # full pipeline: data → LoRA → eval grid → analysis
```

Use `GPU=1 bash run_all.sh` to pick a GPU and `MODEL=... bash run_all.sh` to change the base model. Evaluation is resumable, and results land in `results/` (`summary.md`, CSVs, figures, per-episode trajectories).

| File | Role |
|---|---|
| `tools.py` | Sandbox and tools with Pydantic argument schemas |
| `harness.py` | Agent loop, parsing, validation, feedback conditions, retries, context management |
| `tasks.py` | 15 evaluation tasks with automatic checkers |
| `llm.py` | Hugging Face backend (+ LoRA adapter) and a mock model |
| `make_lora_data.py` | Gold-trajectory generator for held-out training tasks |
| `train_lora.py` | LoRA SFT with assistant-only loss |
| `run_eval.py` / `analyze.py` | Resumable evaluation runner; tables and figures |

## Limitations

The benchmark is small (one task changes the success rate by 6.7 points) and only one model size was tested. The training tasks share tools and style with the evaluation tasks, so part of the LoRA gain is in-distribution. The recovery-rate metric counts any valid follow-up call, even when the model abandons its original action.

## References

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Yang et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, NeurIPS 2024
- Gou et al., *CRITIC: LLMs Can Self-Correct with Tool-Interactive Critiquing*, ICLR 2024
- Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet*, ICLR 2024
- Qwen Team, *Qwen2.5 Technical Report*, 2024

## License

MIT
