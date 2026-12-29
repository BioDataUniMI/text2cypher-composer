"""Llama-3.1-8B (base model, no chat template): loading, prompt rendering and generation."""
from __future__ import annotations

import re

import torch
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B"
DEFAULT_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"  # main on 2026-12-23

# Text Llama appends after the query when it does not stop.
_TAIL = re.compile(r"^\s*(?:question|answer|explanation|note|examples?|cypher query|neo4j output|output|"
                   r"\[query natural language\]|\[query cypher\]|\[output neo4j\])\s*:?", re.I)
_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|(?<!`)`[^`\n]+`(?!`)")


def load_tokenizer(model_id, revision=None):
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def load_model(model_id, revision=None, adapter=None, device=None):
    """Always BF16, never quantized: base and fine-tuned must run at the same precision."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model


def render_prompt(tokenizer, messages, thinking=False):
    """Plain text, identical in training and inference. Ends with "Cypher query:" and a newline."""
    return (tokenizer.bos_token or "") + "\n\n".join(m["content"] for m in messages) + "\n"


def first_query(text):
    """Keep the first query and drop whatever the model adds after it. No extra text, no change."""
    text = re.sub(r"<\|[^|>]*\|>", "", text).strip()
    text = re.sub(r"^```(?:cypher)?\s*", "", text, flags=re.I)
    # String literals are masked (same length) so the cut never falls inside a value.
    masked = _LITERAL.sub(lambda m: "x" * len(m.group()), text)
    ends = [i for i in (masked.find(";"), masked.find("```")) if i >= 0]
    pos, seen_return = 0, False
    for line in masked.splitlines(keepends=True):
        if pos and (_TAIL.match(line) or (seen_return and not line.strip()
                                          and not re.match(r"\s*union\b", masked[pos:], re.I))):
            ends.append(pos)
            break
        seen_return = seen_return or bool(re.search(r"\breturn\b", line, re.I))
        pos += len(line)
    return text[:min(ends)].strip() if ends else text


class StopAfterQuery(StoppingCriteria):
    """Stop generating once the first query is complete and the model is already writing something else.

    Only complete lines are checked: a half-written string or UNION must not stop it.
    """

    def __init__(self, tokenizer, prompt_len):
        self.tokenizer, self.prompt_len = tokenizer, prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        lines = text[:text.rfind("\n") + 1].strip()
        done = bool(lines) and not lines.startswith("```") and first_query(lines) != lines
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def as_runnable(model, tokenizer, thinking=False, temperature=0.0, top_p=0.95, top_k=20, max_new_tokens=512, seed=0, log=None):
    """Runnable to pass to the composer. `log` keeps the raw answer, before the cut."""
    roles = {"human": "user", "ai": "assistant", "system": "system"}

    def generate(value):
        msgs = value.to_messages() if hasattr(value, "to_messages") else value
        msgs = [{"role": roles[m.type], "content": m.content} if isinstance(m, BaseMessage) else m for m in msgs]
        enc = tokenizer(render_prompt(tokenizer, msgs), return_tensors="pt", add_special_tokens=False).to(model.device)
        torch.manual_seed(seed)
        sampling = {"do_sample": False} if temperature == 0 else {
            "do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id,
                                 pad_token_id=tokenizer.eos_token_id, **sampling,
                                 stopping_criteria=StoppingCriteriaList(
                                     [StopAfterQuery(tokenizer, enc["input_ids"].shape[1])]))
        new = out[0, enc["input_ids"].shape[1]:]
        raw = tokenizer.decode(new, skip_special_tokens=False)
        if log is not None:
            log.append({"new_tokens": len(new), "raw": raw,
                        "hit_limit": len(new) >= max_new_tokens and new[-1].item() != tokenizer.eos_token_id})
        return first_query(raw)

    return RunnableLambda(generate)
