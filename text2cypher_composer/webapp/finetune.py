"""Fine-tuning from the app: datasets, and LoRA trainings run as separate processes.

A training is a folder, `<app folder>/finetuned/<name>/`, and its state is the files in it. This way
it goes on when the app is closed, and is found again when the app is reopened:

- `config.json`: the settings it was started with; `train.json`: its examples
- `progress.json`: written by the training process (see `train.py`), which also touches `alive`
- `stop`: created by the app to ask the process to end
- `log.txt`: the process's output; `adapter/`: the result
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from ..finetune_dataset import build_gpt_finetune_jsonl, split_finetune_dataset, write_local_finetune_dataset
from ..finetuning import DEFAULT_BASE_MODEL
from . import benchmark

LIBRARIES = ("torch", "transformers", "accelerate", "peft", "datasets", "langchain_huggingface")
SUGGESTED_MODELS = [DEFAULT_BASE_MODEL, "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
SILENT_SECONDS = 60  # a training process that hasn't touched `alive` for this long is dead

# The settings the page offers, besides the starting model. `max_length` is the only one with a trap: see its help.
FIELDS: List[Dict[str, Any]] = [
    {"name": "num_train_epochs", "label": "Epochs", "kind": "number", "min": 1, "max": 100, "help": "How many times the model sees every example."},
    {"name": "learning_rate", "label": "Learning rate", "kind": "number", "min": 1e-7, "max": 1, "step": "any"},
    {"name": "max_length", "label": "Longest example, tokens", "kind": "number", "min": 32, "max": 32768,
     "help": "Question and query together: longer ones are cut."},
    {"name": "per_device_train_batch_size", "label": "Batch size", "kind": "number", "min": 1, "max": 256, "help": "Lower it if memory runs out."},
    {"name": "gradient_accumulation_steps", "label": "Batches per update", "kind": "number", "min": 1, "max": 256},
    {"name": "lora_r", "label": "LoRA rank", "kind": "number", "min": 1, "max": 512},
    {"name": "lora_alpha", "label": "LoRA alpha", "kind": "number", "min": 1, "max": 1024},
]


def _limited(name: str, default: Any) -> Any:
    limits = next(f for f in FIELDS if f["name"] == name)
    return Field(default, ge=limits["min"], le=limits["max"])


class LoRA(BaseModel):
    """The `LoRATrainingConfig` fields the interface offers."""

    base_model: str
    load_in_4bit: bool = True
    num_train_epochs: int = _limited("num_train_epochs", 3)
    learning_rate: float = _limited("learning_rate", 2e-4)
    lora_r: int = _limited("lora_r", 16)
    lora_alpha: int = _limited("lora_alpha", 32)
    max_length: int = _limited("max_length", 512)
    per_device_train_batch_size: int = _limited("per_device_train_batch_size", 2)
    gradient_accumulation_steps: int = _limited("gradient_accumulation_steps", 8)


def home() -> Path:
    return benchmark.app_home() / "finetuned"


def write_json(path: Path, value: Any) -> None:
    """Replace the file in one step, so it's never read half written."""
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)


def split(dataset: str, test_percent: float) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Training and test examples, and how many were dropped from training because the test set has them."""
    df = benchmark.load(dataset, None)
    if not test_percent:
        return df, df.iloc[:0], 0
    leveled = df if "level" in df else df.assign(level="all")
    train, test = split_finetune_dataset(leveled, test_frac=test_percent / 100)
    seen = train["question"].isin(test["question"]) | train["cypher"].isin(test["cypher"])
    train = train[~seen].reset_index(drop=True)
    if "level" not in df:
        train, test = train.drop(columns="level"), test.drop(columns="level")
    return train, test, int(seen.sum())


def chat_jsonl(dataset: str, test_percent: float) -> str:
    """The training examples in the chat format hosted fine-tuning services take."""
    train, _, _ = split(dataset, test_percent)
    with tempfile.TemporaryDirectory() as folder:
        return build_gpt_finetune_jsonl(train, Path(folder) / "train.jsonl").path.read_text(encoding="utf-8")


def gpu() -> Optional[str]:
    """The NVIDIA GPU's name, if there is one."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def missing_libraries(load_in_4bit: bool = False) -> List[str]:
    return [m for m in (*LIBRARIES, *(["bitsandbytes"] if load_in_4bit else [])) if not find_spec(m)]


def _read(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def describe(folder: Path) -> Dict[str, Any]:
    config, progress = _read(folder / "config.json"), _read(folder / "progress.json")
    status, error = progress.get("status", "failed"), progress.get("error")
    if status == "running":
        try:
            silent = time.time() - (folder / "alive").stat().st_mtime
        except OSError:
            silent = math.inf
        if silent > SILENT_SECONDS:
            status, error = "failed", "The training process ended unexpectedly, for example because memory ran out."
        elif (folder / "stop").exists():
            progress["phase"] = "Stopping"
    log = ""
    if status == "failed":
        try:
            log = (folder / "log.txt").read_text(encoding="utf-8", errors="replace")[-3000:]
        except OSError:
            pass
    return {
        **config,
        "name": folder.name,
        "status": status,
        "error": error,
        "log": log,
        "phase": progress.get("phase"),
        "step": progress.get("step", 0),
        "steps": progress.get("steps", 0),
        "seconds": round((progress.get("updated") or 0) - config.get("started", 0)) if progress.get("updated") else 0,
        "seconds_left": progress.get("seconds_left"),
        "losses": progress.get("losses", []),
        "adapter_path": str(folder / "adapter") if status == "done" else None,
    }


def count_steps(examples: int, training: Dict[str, Any]) -> int:
    """How many times the model is updated."""
    batches = math.ceil(examples / training["per_device_train_batch_size"])
    return max(1, batches // training["gradient_accumulation_steps"]) * training["num_train_epochs"]


def list_runs() -> List[Dict[str, Any]]:
    runs = [describe(p.parent) for p in home().glob("*/config.json")]
    return sorted(runs, key=lambda r: r.get("started", 0), reverse=True)


def start(name: str, dataset: str, test_percent: float, training: Dict[str, Any]) -> Dict[str, Any]:
    """Start a training. `training` holds `LoRATrainingConfig` fields."""
    if not name.strip():
        raise ValueError("Give the training a name.")
    if not training["base_model"].strip():
        raise ValueError("Choose the model to start from.")
    missing = missing_libraries(training["load_in_4bit"])
    if missing:
        raise ValueError(f'Missing libraries: {", ".join(missing)}. Install them with pip install "text2cypher-composer[finetune]"')
    if training["load_in_4bit"] and not gpu():
        raise ValueError("Loading in 4 bits needs an NVIDIA GPU, and this computer has none.")
    if any(r["status"] == "running" for r in list_runs()):
        raise ValueError("Another training is running: wait for its end, or stop it.")
    train, test, _ = split(dataset, test_percent)
    if train.empty:
        raise ValueError("There are no examples left for training.")
    folder = home() / benchmark._safe(name.strip())
    test_name = f"{folder.name} test set" if len(test) else None
    if folder.exists():
        raise ValueError(f"There is already a training called {folder.name}: choose another name.")
    if test_name and benchmark.path_of(test_name).exists():
        raise ValueError(f"There is already a benchmark called {test_name}: choose another name.")

    folder.mkdir(parents=True)
    write_local_finetune_dataset(train, folder / "train.json")
    if test_name:
        benchmark.write(test_name, test.to_dict("records"))
    steps = count_steps(len(train), training)
    config = {
        "dataset": dataset,
        "examples": len(train),
        "test_benchmark": test_name,
        "started": time.time(),
        "training": {**training, "logging_steps": min(10, max(1, steps // 20))},
    }
    write_json(folder / "progress.json", {"status": "running", "phase": "Starting"})
    (folder / "alive").touch()
    write_json(folder / "config.json", config)

    package_root = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))
    with open(folder / "log.txt", "wb") as log:
        subprocess.Popen(
            [sys.executable, "-m", f"{__package__}.train", str(folder)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=folder, env={**os.environ, "PYTHONPATH": path},
            start_new_session=True,  # closing the app must not end it
        )
    return describe(folder)


def stop(name: str) -> None:
    folder = home() / benchmark._safe(name)
    if not (folder / "config.json").is_file():
        raise ValueError(f"There is no training called {name}.")
    (folder / "stop").touch()
