"""LoRA fine-tuning on gold tool-call trajectories.

One training example per assistant turn: the input is the conversation up to and including
that turn; the loss is computed only on the assistant turn's tokens (prompt tokens masked).

  python train_lora.py --data data/lora_train.jsonl --out adapters/lora
"""
import argparse
import json
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def build_examples(tok, path, max_len):
    examples, skipped = [], 0
    for line in open(path):
        msgs = json.loads(line)["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs[: i + 1], tokenize=False)
            if not full.startswith(prompt):  # template must be prefix-consistent
                skipped += 1
                continue
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_len:
                skipped += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            examples.append({"input_ids": f_ids, "labels": labels})
    print(f"built {len(examples)} examples ({skipped} skipped)")
    return examples


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/lora_train.jsonl")
    ap.add_argument("--out", default="adapters/lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2048)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    data = build_examples(tok, a.data, a.max_len)
    random.Random(0).shuffle(data)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16  # e.g. RTX 2080 Ti
    dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    print(f"precision: {'bf16' if use_bf16 else 'fp16' if use_fp16 else 'fp32'}")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if use_fp16:  # fp16 mixed precision needs the trainable (LoRA) weights in fp32
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.print_trainable_parameters()

    total_steps = max(1, int(len(data) * a.epochs / (a.batch * a.grad_accum)))
    args = TrainingArguments(
        output_dir=a.out + "_ckpt", num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * total_steps)),
        logging_steps=10, save_strategy="no", bf16=use_bf16, fp16=use_fp16,
        report_to="none", remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=Collator(pad_id))
    trainer.train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(a.out + "/train_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    print("saved adapter to", a.out)


if __name__ == "__main__":
    main()
