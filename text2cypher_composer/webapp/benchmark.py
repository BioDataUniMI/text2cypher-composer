"""Benchmarks: uploaded question/ground-truth sets, and their evaluation in the background."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from ..evaluation import EvaluationReport, QuestionEvaluation, save_evaluation_report, summarize_evaluations

QUESTION_COLUMNS = ("question", "nl_question", "natural_language_question", "nl")
CYPHER_COLUMNS = ("cypher", "gold_cypher", "cypher_query", "ground_truth", "query")

MAX_JOBS = 10
# A page that is closed stops asking for progress: don't keep spending its owner's credits.
ABANDONED_SECONDS = 300


def app_home() -> Path:
    """Where the app keeps its files."""
    return Path(os.environ.get("TEXT2CYPHER_COMPOSER_HOME", Path.home() / ".text2cypher-composer")).absolute()


def home() -> Path:
    return app_home() / "benchmarks"


def _safe(name: str) -> str:
    return re.sub(r"[^\w .()+-]", "_", name).strip(" .") or "benchmark"


def _records(filename: str, text: str) -> List[Dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    text = text.lstrip("\ufeff")
    try:
        if suffix == ".csv":
            header = text.split("\n", 1)[0]
            records: Any = list(csv.DictReader(io.StringIO(text), delimiter=";" if header.count(";") > header.count(",") else ","))
        elif suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        elif suffix == ".json":
            records = json.loads(text)
        else:
            raise ValueError(f"{filename}: use a .json, .jsonl or .csv file.")
    except json.JSONDecodeError as e:
        raise ValueError(f"{filename} isn't valid JSON (line {e.lineno}).") from e
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{filename} must hold a list of questions.")
    return records


def _column(records: List[Dict[str, Any]], names: Any, filename: str) -> str:
    present = {str(k).strip().lower(): k for k in records[0]}
    for name in names:
        if name in present:
            return present[name]
    raise ValueError(f"{filename} has no '{names[0]}' column. Its columns are: {', '.join(map(str, records[0]))}.")


def parse(files: Dict[str, str]) -> List[Dict[str, Any]]:
    """Merge uploaded files into one benchmark. With several, each file's name is its level."""
    rows: List[Dict[str, Any]] = []
    for filename, text in files.items():
        records = _records(filename, text)
        question = _column(records, QUESTION_COLUMNS, filename)
        cypher = _column(records, CYPHER_COLUMNS, filename)
        for i, record in enumerate(records, 1):
            values = [str(record.get(c) or "").strip() for c in (question, cypher)]
            if not all(values):
                raise ValueError(f"{filename}: entry {i} has no question or no ground truth.")
            extra = {str(k): v for k, v in record.items() if k not in (question, cypher) and k is not None}
            if len(files) > 1:
                extra.setdefault("level", Path(filename).stem)
            rows.append({"question": values[0], "cypher": values[1], **extra})
    return rows


def save(files: Dict[str, str]) -> Dict[str, Any]:
    if not files:
        raise ValueError("Choose at least one file.")
    rows = parse(files)
    names = [Path(f).stem for f in files]
    name = _safe(names[0] if len(names) == 1 else f"{names[0]} + {len(names) - 1} more")
    write(name, rows)
    return {"name": name, "questions": len(rows)}


def write(name: str, rows: List[Dict[str, Any]]) -> None:
    home().mkdir(parents=True, exist_ok=True)
    path_of(name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def path_of(name: str) -> Path:
    return home() / f"{_safe(name)}.json"


def list_benchmarks() -> List[Dict[str, Any]]:
    out = []
    for path in sorted(home().glob("*.json")):
        try:
            out.append({"name": path.stem, "questions": len(json.loads(path.read_text(encoding="utf-8")))})
        except (ValueError, OSError):
            continue
    return out


def load(name: str, limit: Optional[int]) -> pd.DataFrame:
    """The benchmark, or a random (but always the same) sample of it, in its original order."""
    path = path_of(name)
    if not path.is_file():
        raise ValueError(f"There is no benchmark called {name}: upload it again.")
    df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return df.sample(limit, random_state=42).sort_index() if limit and limit < len(df) else df


class Stopped(Exception):
    """Raised from the progress callback to end an evaluation early."""


@dataclass
class Job:
    technique: str
    model: str
    k: int
    total: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "running"  # then "done", "stopped" or "failed"
    error: Optional[str] = None
    details: List[QuestionEvaluation] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    seconds: float = 0.0
    last_asked: float = field(default_factory=time.monotonic)
    stop: bool = False

    def report(self) -> EvaluationReport:
        details = list(self.details)
        return EvaluationReport(summarize_evaluations(details, self.technique, self.model, self.k), details)

    def describe(self, after: int = 0) -> Dict[str, Any]:
        self.last_asked = time.monotonic()
        report = self.report()
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "done": len(report.details),
            "total": self.total,
            "seconds": round(self.seconds or time.monotonic() - self.started, 1),
            "summary": report.summary if report.details else None,
            "rows": [_row(d, self.k) for d in report.details[after:]],
        }


def _row(d: QuestionEvaluation, k: int) -> Dict[str, Any]:
    """What the interface shows of one question: `to_dataframe()` without the bulky columns."""
    first = d.attempts[0]
    return {
        "question": d.question,
        **{key: d.extra[key] for key in ("ID", "level") if key in d.extra},
        **{f"pass@{j}": d.pass_at(j) for j in range(1, k + 1)},
        "coverage": d.coverage,
        "jaccard": d.jaccard,
        "jaro_winkler": d.jaro_winkler,
        "levenshtein": d.levenshtein,
        "executed": first.executed,
        "gold_rows": len(d.gold_data),
        "generated_rows": len(first.result or []),
        "gold_cypher": d.gold_cypher,
        "generated_cypher": first.cypher,
        "execution_error": first.execution_error,
        "gold_error": d.gold_error,
        "prompt_tokens": first.prompt_tokens,
    }


_jobs: Dict[str, Job] = {}


def start(job: Job, evaluate: Callable[[Callable[[QuestionEvaluation], None]], Any]) -> Job:
    """Run `evaluate(on_question)` in the background, collecting its results in `job`."""

    def on_question(detail: QuestionEvaluation) -> None:
        job.details.append(detail)
        if job.stop or time.monotonic() - job.last_asked > ABANDONED_SECONDS:
            raise Stopped

    def work() -> None:
        status, error = "done", None
        try:
            evaluate(on_question)
        except Stopped:
            status = "done" if len(job.details) == job.total else "stopped"
        except Exception as e:  # keep what was evaluated so far
            status, error = "failed", f"{type(e).__name__}: {e}"
        job.seconds, job.error = time.monotonic() - job.started, error
        job.status = status

    _jobs[job.id] = job
    finished = [i for i, j in _jobs.items() if j.status != "running"]
    for old in finished[: max(0, len(_jobs) - MAX_JOBS)]:
        del _jobs[old]
    threading.Thread(target=work, daemon=True).start()
    return job


def get(job_id: str) -> Optional[Job]:
    return _jobs.get(job_id)


def to_excel(rows: List[Dict[str, Any]]) -> bytes:
    """Rows as a spreadsheet. Text that looks like a formula stays text."""
    from openpyxl import Workbook

    columns = list(dict.fromkeys(k for r in rows for k in r))
    book = Workbook()
    sheet = book.active
    for y, values in enumerate([columns, *([r.get(c) for c in columns] for r in rows)], 1):
        for x, value in enumerate(values, 1):
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            if isinstance(value, str):
                value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
            cell = sheet.cell(y, x, value)
            if cell.data_type == "f":
                cell.data_type = "s"
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def report_excel(job: Job) -> bytes:
    """The same spreadsheet `save_evaluation_report` writes."""
    with tempfile.TemporaryDirectory() as folder:
        return save_evaluation_report(job.report(), folder)["xlsx"].read_bytes()
