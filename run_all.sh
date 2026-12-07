#!/bin/bash
# Full pipeline. Usage:  bash run_all.sh            (all steps on GPU 0)
#                        GPU=1 bash run_all.sh      (pick a GPU)
# Every eval step resumes where it stopped, so re-running after a crash is safe.
set -e
export CUDA_VISIBLE_DEVICES=${GPU:-0}
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
SEEDS=${SEEDS:-0,1,2}

echo "== 0. sanity tests";            python test_harness.py
echo "== 1. LoRA training data";      python make_lora_data.py --n 400 --out data/lora_train.jsonl
echo "== 2. LoRA fine-tuning";        [ -f adapters/lora/adapter_config.json ] || \
                                      python train_lora.py --model $MODEL --data data/lora_train.jsonl --out adapters/lora
echo "== 3. base model, C0/C1/C2";    python run_eval.py --model $MODEL --label base --conditions none,generic,specific --retries 2 --seeds $SEEDS
echo "== 4. LoRA model, C0/C1/C2";    python run_eval.py --model $MODEL --adapter adapters/lora --label lora --conditions none,generic,specific --retries 2 --seeds $SEEDS
echo "== 5. retry sweep (C2)";        python run_eval.py --model $MODEL --label base --conditions specific --retries 0,1,3 --seeds $SEEDS
                                      python run_eval.py --model $MODEL --adapter adapters/lora --label lora --conditions specific --retries 0,1,3 --seeds $SEEDS
echo "== 6. analysis";                python analyze.py --results results
echo "done. see results/summary.md and results/*.png"
