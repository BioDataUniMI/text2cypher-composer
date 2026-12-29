"""BF16 LoRA on Llama. Loss only on the Cypher and the end-of-text token.

Defaults: r 16, alpha 32, lr 2e-4, 3 epochs, 16 examples per step, linear lr decay.
Without validation (--val-frac 0) it trains on every example and saves the final model.

--measure: measure time and memory on 40 examples, including the 5 longest, without saving anything.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from llama_common import DEFAULT_MODEL, DEFAULT_REVISION, load_model, load_tokenizer, render_prompt

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, row, max_length):
    prompt = tok(render_prompt(tok, row["messages"]), add_special_tokens=False)["input_ids"]
    answer = tok(row["cypher"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    assert answer[-1] == tok.eos_token_id
    return (prompt, answer) if len(prompt) + len(answer) <= max_length else None


def loss_of(model, row, device):
    """Logits are computed only on the answer: on long prompts the rest would take a lot of memory."""
    prompt, answer = row
    ids = torch.tensor([prompt + answer], device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer) + 1).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -len(answer):])


def val_loss(model, rows, device):
    model.eval()
    with torch.no_grad():
        tot = sum(loss_of(model, r, device).item() * len(r[1]) for r in rows)
    model.train()
    return tot / sum(len(r[1]) for r in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--val-frac", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--max-gib", type=float, default=28)
    p.add_argument("--max-hours", type=float, default=12)
    a = p.parse_args()
    if not a.measure and Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = load_tokenizer(a.model, a.revision)
    lines = [json.loads(line) for line in Path(a.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    enc = [e for e in (encode(tok, r, a.max_length) for r in lines) if e]
    size = lambda e: len(e[0]) + len(e[1])
    lens = sorted(map(size, enc))
    print(f"examples {len(enc)}, dropped as too long {len(lines) - len(enc)}, "
          f"median tokens {lens[len(lens) // 2]}, max {lens[-1]}", flush=True)
    if len(enc) < 0.95 * len(lines):
        raise SystemExit("GATE FAILED: more than 5% of the examples were dropped")
    print("--- end of the first example ---\n" + tok.decode((enc[0][0] + enc[0][1])[-150:]), flush=True)

    model = load_model(a.model, a.revision)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [q for q in model.parameters() if q.requires_grad]
    for q in params:
        q.data = q.data.float()
    device = next(model.parameters()).device
    model.train()

    random.shuffle(enc)
    n_val = max(1, int(len(enc) * a.val_frac)) if a.val_frac else 0
    val, train = enc[:n_val], enc[n_val:]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    if a.measure:
        longest = sorted(enc, key=size)[-5:]
        for r in longest:
            loss_of(model, r, device).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rows = random.sample(train, min(35, len(train)))
        t = time.time()
        for r in rows:
            loss_of(model, r, device).backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t) / len(rows)
        hours = sec * (len(train) + n_val / 3) * a.epochs / 3600
        gib = torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else 0.0
        print(f"MEASURE seconds per example {sec:.2f}, estimated hours {hours:.1f}, peak {gib:.1f} GiB")
        if gib > a.max_gib or hours > a.max_hours:
            raise SystemExit("GATE FAILED: memory or duration over the limit")
        return

    steps = a.epochs * math.ceil(len(train) / a.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    best = val_loss(model, val, device) if val else None
    print(f"validation loss before training {best}", flush=True)
    step = 0
    for ep in range(a.epochs):
        random.shuffle(train)
        for g in range(0, len(train), a.grad_accum):
            group, tot = train[g:g + a.grad_accum], 0.0
            for r in group:
                loss = loss_of(model, r, device) / len(group)
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                print(f"step {step}/{steps} loss {tot:.4f}", flush=True)
        v = val_loss(model, val, device) if val else None
        print(f"epoch {ep + 1}: validation loss {v}", flush=True)
        if (val and v < best) or (not val and ep == a.epochs - 1):
            best = v
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
            print(f"saved to {a.out}", flush=True)
    if not Path(a.out, "adapter_config.json").exists():
        raise SystemExit("GATE FAILED: the validation loss never improved, no adapter saved")
    Path(a.out, "training_args.json").write_text(json.dumps(vars(a) | {"best_val_loss": best}, indent=2))


if __name__ == "__main__":
    main()
