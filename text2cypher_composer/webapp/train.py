"""The process that runs one LoRA training: `python -m text2cypher_composer.webapp.train <folder>`.

See `finetune.py` for the files it reads and writes.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from ..finetuning import LoRATrainingConfig, finetune_lora
from .finetune import write_json


class Progress:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.state: Dict[str, Any] = {"status": "running", "losses": []}
        self.lock = threading.Lock()

    def update(self, **changes: Any) -> None:
        with self.lock:
            self.state.update(changes, updated=time.time())
            write_json(self.folder / "progress.json", self.state)

    def watch(self) -> None:
        """Show the process is alive, and end it as soon as the app asks to, whatever it's doing."""
        while True:
            (self.folder / "alive").touch()
            if (self.folder / "stop").exists():
                self.update(status="stopped", phase=None)
                os._exit(0)
            time.sleep(1)


def make_callback(progress: Progress) -> Any:
    from transformers import TrainerCallback

    class Report(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self.began = time.monotonic()
            progress.update(phase="Training", step=0, steps=state.max_steps)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            pace = (time.monotonic() - self.began) / state.global_step
            progress.update(step=state.global_step, seconds_left=round(pace * (state.max_steps - state.global_step)))

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
            if logs and "loss" in logs:
                progress.update(losses=[*progress.state["losses"], {"step": state.global_step, "loss": float(logs["loss"])}])

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            progress.update(phase="Saving", seconds_left=None)

    return Report()


def main(folder: Path) -> int:
    progress = Progress(folder)
    threading.Thread(target=progress.watch, daemon=True).start()
    checkpoints = folder / "adapter-checkpoints"  # where finetune_lora puts them
    try:
        progress.update(phase="Downloading and loading the model")
        training = json.loads((folder / "config.json").read_text(encoding="utf-8"))["training"]
        examples = pd.DataFrame(json.loads((folder / "train.json").read_text(encoding="utf-8")))
        config = LoRATrainingConfig(output_dir=str(folder / "adapter"), **training)
        finetune_lora(examples, config, callbacks=[make_callback(progress)])
        shutil.rmtree(checkpoints, ignore_errors=True)
        progress.update(status="done", phase=None)
        return 0
    except BaseException as e:
        progress.update(status="failed", phase=None, error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
