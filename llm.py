"""LLM backends: a Hugging Face model (optionally with a LoRA adapter) and a mock for testing."""
import json
import random


def pick_dtype(torch):
    """bf16 on Ampere+ GPUs, fp16 on older GPUs (e.g. RTX 2080 Ti), fp32 on CPU."""
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class HFModel:
    def __init__(self, model_name, adapter=None, max_new_tokens=512, temperature=0.7, top_p=0.9):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        dtype = pick_dtype(torch)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()
        self.model = model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def generate(self, messages, seed=0):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        self.torch.manual_seed(seed)
        kw = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.pad_id)
        if self.temperature > 0:
            kw.update(do_sample=True, temperature=self.temperature, top_p=self.top_p)
        else:
            kw.update(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        n_in = enc["input_ids"].shape[1]
        new = out[0, n_in:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), int(n_in), int(new.shape[0])


class MockModel:
    """Random noisy policy, only for testing the harness without a GPU."""

    def __init__(self, p_bad=0.4):
        self.p_bad = p_bad

    def generate(self, messages, seed=0):
        rng = random.Random(seed)
        last = messages[-1]["content"]
        if rng.random() < self.p_bad:
            out = rng.choice([
                'Sure! Here is the call: {"tool": "list_dir", "args": {"path": "."}',  # truncated JSON
                '{"thought": "x", "tool": "ls", "args": {}}',                          # unknown tool
                '{"thought": "x", "tool": "read_file", "args": {"file": "a.txt"}}',    # wrong arg name
                '{"thought": "x", "tool": "read_file", "args": {"path": "../etc/passwd"}}',
                "I will now list the files.",
            ])
        elif "Observation" in last and rng.random() < 0.3:
            out = json.dumps({"thought": "done", "tool": "finish", "args": {"answer": "done"}})
        else:
            out = "```json\n" + json.dumps({"thought": "look", "tool": "list_dir", "args": {"path": "."}}) + "\n```"
        return out, sum(len(m["content"]) for m in messages) // 4, len(out) // 4
