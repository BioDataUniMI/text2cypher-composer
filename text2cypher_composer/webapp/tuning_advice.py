"""What the assistant knows about the Fine-tuning page: how it works, and what is on it now."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from . import benchmark, finetune

NAME = "Fine-tuning"  # what proposals call the page, in place of a widget's name
NODE_ID = "finetuning"
MAX_TRAININGS = 4
MAX_LOG = 1500  # characters
LOSS_POINTS = 8

GUIDE = """The user is on the Fine-tuning page: unless they say otherwise, they are asking about it, not about the canvas.

How the page works:
- Left: the form for a new training. Right: Trainings, with progress, loss and results.
- It trains a LoRA adapter, a small addition to an open model, on the computer running the app. It needs the finetune \
libraries and, realistically, an NVIDIA GPU. One training at a time. It goes on when the page or the app is closed.
- Examples: a set of questions with their queries, uploaded as JSON, JSONL or CSV with a question and a cypher column. \
"Kept for testing, %" holds back a part of every level, which becomes a benchmark called "<training name> test set"; \
examples sharing a question or a query with it are left out of the training.
- The model learns to go from the question alone to the query: the schema isn't in the training examples. So it learns this \
database's names and query patterns, and it must be trained again for another database.
- Starting model: a Hugging Face id or a local folder. Llama models need their licence accepted on Hugging Face and \
huggingface-cli login; the suggested Qwen models don't.
- Every example is padded to "Longest example, tokens": much more than needed wastes memory and time. If it's too low, the \
end of the example is cut, and that is the query: worse than wasting memory.
- Updates = examples / Batch size / Batches per update x Epochs. Batch size x Batches per update is the effective batch.
- When done, "Add to the canvas" creates a Local model widget. A stopped training leaves nothing usable.
- "Training examples in chat format" downloads a JSONL file for hosted fine-tuning services. OpenAI's own closed on \
15 December 2026.
- To use a server's GPU: start the app there with text2cypher-composer-app --no-browser, close the local one, run \
ssh -L 8321:127.0.0.1:8321 user@server on this computer and open http://127.0.0.1:8321.

Advice you can draw on:
- Before training: a Schema widget, or a Retriever using the same examples, is quicker to try and may be enough. Training is \
worth it when the examples are many and varied, or an open model must do without long prompts.
- Quality and variety of the examples matter more than settings: they should cover the kinds of question users will ask, and \
their queries must be right. A few dozen are rarely enough.
- Memory ran out (out of memory, or the process ended unexpectedly): in this order, lower Longest example if the page says \
it's much higher than needed, which costs nothing; turn on "Load in 4 bits" if there is an NVIDIA GPU; set Batch size to 1 and \
raise Batches per update to the value given on the page, which keeps the effective batch; choose a smaller starting model. \
The first ones can be proposed together.
- No GPU: only a very small model is practical, as a trial. For real use, a server with a GPU, or the JSONL file with a \
hosted service.
- The loss is measured on the training examples only. Falling, then flat, is normal. Still falling at the end: more Epochs \
may help. Close to zero early: it may be memorising, so try fewer Epochs or more varied examples. Jumping or growing: \
lower the Learning rate, for example by half. A low loss doesn't prove that the queries are right.
- When asked whether the settings are right, first check Longest example against what the page says is enough.
- Very few updates: the model barely changes. Use more examples or Epochs, or a smaller effective batch.
- LoRA rank: higher learns more but memorises more easily; when changing it, keep LoRA alpha at twice the rank, as by default.
- To know if it's better: on the Pipelines page, run the "<training name> test set" with a Benchmark widget on two pipelines, \
one with the trained model and one with its starting model or the model used now, and connect both to Compare. Start with \
no Schema widget, since it was trained on questions alone, then try with it.
- Settings changed now only affect the next training, which needs a new name.
- You can't start or stop a training, upload examples or add the model to the canvas: tell the user which button to use.

Changes to this page's settings can be proposed like those of widgets, using "Fine-tuning" as the widget's name. Here you may \
also propose a Starting model, among the suggested ones only."""


def fields(gpu: Optional[str]) -> List[Dict[str, Any]]:
    """The settings the assistant may propose to change, described like those of widgets."""
    return [
        {"name": "test_percent", "label": "Kept for testing, %", "kind": "number", "min": 0, "max": 90},
        {"name": "base_model", "label": "Starting model", "kind": "select", "options": finetune.SUGGESTED_MODELS},
        *([{"name": "load_in_4bit", "label": "Load in 4 bits", "kind": "boolean"}] if gpu else []),
        *finetune.FIELDS,
    ]


def values(form: Dict[str, Any]) -> Dict[str, Any]:
    return {**form["training"], "test_percent": form["test_percent"]}


def _is_folder(model: str) -> bool:
    return model.startswith((".", "~", "/", "\\")) or os.path.isabs(model) or os.path.isdir(model)


def _model(model: Any) -> str:
    """The model's name, but not where the user keeps it."""
    text = str(model or "").strip()
    return "a model in a local folder" if text and _is_folder(text) else text or "not chosen"


def _without_paths(text: str, training: Dict[str, Any]) -> str:
    base = str(training.get("base_model") or "")
    private = [str(finetune.home()), str(benchmark.app_home()), *([base] if base and _is_folder(base) else []), str(Path.home())]
    for path in private:
        text = text.replace(path, "~")
    return text


def _examples(form: Dict[str, Any]) -> List[str]:
    if not form["dataset"]:
        return ["Examples: none chosen yet"]
    try:
        train, test, dropped = finetune.split(form["dataset"], form["test_percent"] or 0)
    except ValueError as e:
        return [f"Examples: {e}"]
    lines = [f"Examples: {form['dataset']}: {len(train)} to train, {len(test)} to test, {dropped} left out"]
    if len(train):
        lengths = (train["question"].astype(str).str.len() + train["cypher"].astype(str).str.len()).sort_values()
        longest, typical = int(lengths.iloc[-1]), int(lengths.iloc[len(lengths) // 2])
        needed = longest // 3 + 10  # 3 characters a token is on the safe side for Cypher; 10 for the words around the question
        enough = math.ceil(needed * 1.3 / 64) * 64
        lines.append(
            f"Length of question and query together: typically {typical} characters, at most {longest}, "
            f"so roughly {needed} tokens for the longest one (an estimate)"
        )
        try:
            training = finetune.LoRA(**form["training"]).model_dump()
            lines.append(f"Planned updates with these settings: {finetune.count_steps(len(train), training)}")
            size = training["per_device_train_batch_size"] * training["gradient_accumulation_steps"]
            lines.append(f"Effective batch: {size}. To keep it with Batch size 1, Batches per update must be {size}")
            if training["max_length"] < needed:
                lines.append(f"Longest example is probably too low: queries would be cut. {enough} should be enough")
            elif training["max_length"] >= 2 * enough:
                lines.append(f"Longest example is much higher than needed, which wastes memory and time: {enough} should be enough")
        except ValidationError:
            pass  # still being filled in
    return lines


def _training(run: Dict[str, Any]) -> str:
    settings = run.get("training", {})
    facts = [f"status {run['status']}" + (f" ({run['phase']})" if run["phase"] else "")]
    facts.append(f"{run.get('examples')} examples from {run.get('dataset')}, starting from {_model(settings.get('base_model'))}")
    facts.append(", ".join(f"{f['label']} {settings[f['name']]}" for f in finetune.FIELDS if f["name"] in settings))
    facts.append(f"Load in 4 bits {'on' if settings.get('load_in_4bit') else 'off'}")
    if run["steps"]:
        facts.append(f"step {run['step']} of {run['steps']}")
    if run["seconds"] > 0:
        facts.append(f"{run['seconds']} seconds")
    losses = run["losses"]
    if losses:
        every = max(1, len(losses) // LOSS_POINTS)
        shown = losses[::every] if (len(losses) - 1) % every == 0 else [*losses[::every], losses[-1]]
        facts.append("loss by step: " + ", ".join(f"{p['step']}: {p['loss']:.3g}" for p in shown))
    if run.get("test_benchmark"):
        facts.append(f"its test benchmark: {run['test_benchmark']}")
    if run["error"]:
        facts.append(f"error: {_without_paths(run['error'], settings)[:500]}")
    if run["log"]:
        facts.append(f"end of its log: {_without_paths(run['log'], settings)[-MAX_LOG:]}")
    return f'Training "{run["name"]}": ' + "; ".join(facts)


def describe(form: Dict[str, Any], gpu: Optional[str]) -> str:
    """What is on the page, without the examples themselves or the paths of the user's files."""
    missing, training = finetune.missing_libraries(), form["training"]
    settings = [f"Name = {form['name'].strip() or 'empty'}", f"Starting model = {_model(training.get('base_model'))}"]
    settings.append(f"Kept for testing, % = {form['test_percent']}")
    settings.append(f"Load in 4 bits = {'on' if training.get('load_in_4bit') else 'off'}{'' if gpu else ' (it needs an NVIDIA GPU)'}")
    settings += [f"{f['label']} = {training.get(f['name'])}" for f in finetune.FIELDS]
    runs = finetune.list_runs()
    lines = [
        f"NVIDIA GPU: {gpu or 'none'}",
        f"Missing libraries: {', '.join(missing)}. Install with pip install \"text2cypher-composer[finetune]\"" if missing else "Libraries: installed",
        "Form: " + "; ".join(settings),
        f"Suggested starting models: {', '.join(finetune.SUGGESTED_MODELS)}",
        *_examples(form),
        *(["Trainings, most recent first:"] + [_training(r) for r in runs[:MAX_TRAININGS]] if runs else ["Trainings: none yet"]),
    ]
    if len(runs) > MAX_TRAININGS:
        lines.append(f"and {len(runs) - MAX_TRAININGS} older trainings")
    return "\n".join(lines)
