"""The web app's local HTTP server: a thin JSON layer over `compiler.py` and `run()`."""

from __future__ import annotations

import dataclasses
import math
import os
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlsplit

import neo4j
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_community.graphs import Neo4jGraph
from pydantic import BaseModel, Field

from ..core import run
from ..evaluation import evaluate_technique
from ..rag import RAGDataset
from . import assistant, benchmark, connection, finetune
from .catalog import CATEGORIES, WIDGETS
from .compare import compare_results
from .compiler import MODEL_OPTIONS, Graph, Node, Pipeline, compile_graph, run_options, to_python
from .models import PROVIDERS, list_endpoint_models, list_models, load_model, model_label

STATIC_DIR = Path(__file__).parent / "static"
MAX_ROWS = 5000
EXCEL = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MAX_CONNECTIONS = 4
QUERY_TIMEOUT_SECONDS = 60
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class RunRequest(BaseModel):
    graph: Graph
    generate_id: str


class Endpoint(BaseModel):
    base_url: str
    api_key: str = ""


class Connection(BaseModel):
    uri: str
    username: str = ""
    password: Optional[str] = None  # None keeps the saved one
    database: str = ""
    remember: bool = True


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=50_000)


class LastResult(BaseModel):
    name: str
    cypher: Optional[str] = None
    error: Optional[str] = None
    rows: Optional[int] = None  # how many: the rows themselves are never sent
    prompt_tokens: Optional[int] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    stale: bool = False


class AssistantRequest(BaseModel):
    model: Node
    messages: List[ChatMessage] = Field(min_length=1)
    graph: Graph
    results: List[LastResult] = Field(default_factory=list)


class Upload(BaseModel):
    files: Dict[str, str]  # content by file name


class Rows(BaseModel):
    rows: List[Dict[str, Any]]


class Split(BaseModel):
    dataset: str
    test_percent: float = Field(10, ge=0, le=90)


class LoRA(BaseModel):
    """The `LoRATrainingConfig` fields the interface offers."""

    base_model: str
    load_in_4bit: bool = True
    num_train_epochs: int = Field(3, ge=1, le=100)
    learning_rate: float = Field(2e-4, gt=0, le=1)
    lora_r: int = Field(16, ge=1, le=512)
    lora_alpha: int = Field(32, ge=1, le=1024)
    max_length: int = Field(512, ge=32, le=32768)
    per_device_train_batch_size: int = Field(2, ge=1, le=256)
    gradient_accumulation_steps: int = Field(8, ge=1, le=256)


class Training(Split):
    name: str
    training: LoRA


class QueryResult(BaseModel):
    cypher: str
    rows: List[Dict[str, Any]]


class CompareRequest(BaseModel):
    a: QueryResult
    b: QueryResult


def make_read_only(driver: Any) -> None:
    """Make every session of `driver` read-only, so Neo4j refuses writes in generated Cypher."""
    session, execute_query = driver.session, driver.execute_query

    def read_session(**config: Any) -> Any:
        return session(**{**config, "default_access_mode": neo4j.READ_ACCESS})

    def read_query(*args: Any, **kwargs: Any) -> Any:
        return execute_query(*args, **{**kwargs, "routing_": neo4j.RoutingControl.READ})

    driver.session, driver.execute_query = read_session, read_query


_connections: "OrderedDict[Tuple[Tuple[str, str], ...], Neo4jGraph]" = OrderedDict()
_connections_lock = threading.Lock()
_chroma_lock = threading.Lock()
_training_lock = threading.Lock()


def connect(database: Dict[str, str]) -> Neo4jGraph:
    """A read-only connection, reused across runs so `run()`'s schema cache applies."""
    key = tuple(sorted(database.items()))
    with _connections_lock:
        if key not in _connections:
            kwargs = {("url" if k == "uri" else k): v for k, v in database.items()}
            graph = Neo4jGraph(refresh_schema=False, timeout=QUERY_TIMEOUT_SECONDS, **kwargs)
            make_read_only(graph._driver)
            _connections[key] = graph
            # Evicted connections aren't closed: a run may still be using them.
            if len(_connections) > MAX_CONNECTIONS:
                _connections.popitem(last=False)
        _connections.move_to_end(key)
        return _connections[key]


@lru_cache(maxsize=2)
def load_spacy(name: str) -> Any:
    try:
        import spacy
    except ImportError as e:
        raise ValueError("This schema mode needs spaCy: pip install spacy") from e
    return spacy.load(name)


def build_arguments(pipeline: Pipeline) -> Dict[str, Any]:
    """The arguments `run()` and `evaluate_technique()` share, with every object they need."""
    kwargs = {k: load_model(v) if k in MODEL_OPTIONS else v for k, v in run_options(pipeline).items()}
    if pipeline.dataset is not None:
        settings = dict(pipeline.dataset)
        root = Path(settings.pop("root")).expanduser()
        if not (root / "chroma_db").is_dir():
            raise ValueError(f"No indexed dataset in {root}: it has no chroma_db folder.")
        dataset = RAGDataset.from_root(root, **settings)
        with _chroma_lock:  # Chroma fails when the same folder is opened by two threads at once
            dataset.collection
        kwargs["dataset"] = dataset
    if pipeline.spacy_model:
        kwargs["nlp"] = load_spacy(pipeline.spacy_model)
    if pipeline.uses_ie_engine:
        from ..schemalink_adapter import schemalink_ie_engine

        kwargs["ie_engine"] = schemalink_ie_engine()
    return {
        "model": load_model(pipeline.model),
        "database": connect(pipeline.database),
        "technique": pipeline.technique,
        **kwargs,
    }


def execute(pipeline: Pipeline) -> Any:
    return run(input_NL=pipeline.question, **build_arguments(pipeline))


def start_benchmark(pipeline: Pipeline) -> benchmark.Job:
    settings = pipeline.benchmark
    df = benchmark.load(settings["name"], settings["limit"])
    job = benchmark.Job(pipeline.technique, model_label(pipeline.model), settings["k"], len(df))
    return benchmark.start(
        job, lambda on_question: evaluate_technique(df, k=job.k, on_question=on_question, **build_arguments(pipeline))
    )


def to_jsonable(value: Any) -> Any:
    """Convert a result to plain JSON values (Neo4j dates, points, ... become strings)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if type(value) in (list, tuple, set, frozenset):
        return [to_jsonable(v) for v in value]
    return str(value)


def serialize_result(result: Any) -> Dict[str, Any]:
    rows = result.result
    data = to_jsonable(dataclasses.replace(result, result=rows[:MAX_ROWS] if rows is not None else None))
    data["row_count"] = len(rows) if rows is not None else None
    return data


def describe(pipeline: Pipeline) -> Dict[str, Any]:
    return {
        "generate_id": pipeline.generate_id,
        "node_ids": pipeline.node_ids,
        "technique": pipeline.technique,
        "benchmark": pipeline.benchmark,
        "issues": [dataclasses.asdict(i) for i in pipeline.issues],
        "code": None if pipeline.issues else to_python(pipeline),
    }


def _compile(graph: Graph) -> Any:
    for node in graph.nodes:
        if node.type == "neo4j":
            node.params = connection.fill(node.params)
    try:
        return compile_graph(graph)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def create_app(static_dir: Optional[Path] = None) -> FastAPI:
    app = FastAPI(title="text2cypher-composer app", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next: Any) -> Any:
        """Reject requests other websites could trigger: the server can spend API credits.

        The Host check stops DNS rebinding, the Origin check stops cross-site requests.
        """
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if urlsplit(f"//{host}").hostname not in LOCAL_HOSTS or (origin and origin != f"http://{host}"):
            return JSONResponse({"detail": "Only local requests are allowed."}, status_code=403)
        return await call_next(request)

    @app.get("/api/catalog")
    def catalog() -> Dict[str, Any]:
        return {
            "categories": CATEGORIES,
            "widgets": WIDGETS,
            "can_run_local_models": all(find_spec(m) for m in ("torch", "transformers", "peft")),
            "api_keys": {name: bool(os.environ.get(name)) for name in PROVIDERS},
        }

    @app.get("/api/models")
    def models() -> Dict[str, Any]:
        return list_models()

    @app.post("/api/endpoint-models")
    def endpoint_models(endpoint: Endpoint) -> Dict[str, Any]:
        return list_endpoint_models(endpoint.base_url.strip(), endpoint.api_key)

    @app.get("/api/connection")
    def saved_connection() -> Dict[str, Any]:
        return connection.describe()

    @app.post("/api/connection")
    def save_connection(new: Connection) -> Dict[str, Any]:
        checked(connection.save, new.model_dump(exclude={"remember"}), new.remember)
        return connection.describe()

    @app.post("/api/connection/test")
    def test_connection() -> Dict[str, Any]:
        try:
            connect(connection.load()).query("RETURN 1")
        except Exception as e:  # wrong address, credentials or database name, no network...
            return {"error": str(e) or type(e).__name__}
        return {"error": None}

    @app.post("/api/connection/forget")
    def forget_connection() -> Dict[str, Any]:
        connection.forget()
        return connection.describe()

    @app.post("/api/compile")
    def compile_(graph: Graph) -> Dict[str, Any]:
        return {"pipelines": [describe(p) for p in _compile(graph)]}

    def ready_pipeline(request: RunRequest) -> Pipeline:
        pipeline = next((p for p in _compile(request.graph) if p.generate_id == request.generate_id), None)
        if pipeline is None:
            raise HTTPException(404, "No such pipeline.")
        if pipeline.issues:
            raise HTTPException(400, " ".join(i.message for i in pipeline.issues))
        return pipeline

    @app.post("/api/run")
    def run_(request: RunRequest) -> Dict[str, Any]:
        pipeline = ready_pipeline(request)
        if pipeline.benchmark:
            raise HTTPException(400, "This pipeline runs a benchmark.")
        started = time.perf_counter()
        try:
            result = execute(pipeline)
        except Exception as e:  # anything can fail here: LLM provider, Neo4j, missing extras
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e
        data = {**serialize_result(result), "model": model_label(pipeline.model)}
        return {"result": data, "seconds": round(time.perf_counter() - started, 2)}

    @app.post("/api/assistant")
    def ask_assistant(request: AssistantRequest) -> Dict[str, Any]:
        messages, results = ([m.model_dump() for m in items] for items in (request.messages, request.results))
        try:
            return to_jsonable(assistant.ask(request.model, messages, request.graph, results))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # the provider refused, no network, missing extras...
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e

    @app.get("/api/benchmarks")
    def benchmarks() -> List[Dict[str, Any]]:
        return benchmark.list_benchmarks()

    @app.post("/api/benchmarks")
    def upload_benchmark(upload: Upload) -> Dict[str, Any]:
        try:
            return benchmark.save(upload.files)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    def find_job(job_id: str) -> benchmark.Job:
        job = benchmark.get(job_id)
        if job is None:
            raise HTTPException(404, "This benchmark run is no longer available: the app was restarted.")
        return job

    @app.post("/api/benchmark-runs")
    def run_benchmark(request: RunRequest) -> Dict[str, Any]:
        pipeline = ready_pipeline(request)
        if not pipeline.benchmark:
            raise HTTPException(400, "This pipeline has no benchmark.")
        try:
            return to_jsonable(start_benchmark(pipeline).describe())
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/benchmark-runs/{job_id}")
    def benchmark_progress(job_id: str, after: int = 0) -> Dict[str, Any]:
        return to_jsonable(find_job(job_id).describe(after))

    @app.post("/api/benchmark-runs/{job_id}/stop")
    def stop_benchmark(job_id: str) -> Dict[str, Any]:
        find_job(job_id).stop = True
        return {}

    @app.get("/api/benchmark-runs/{job_id}/report")
    def benchmark_report(job_id: str, format: str = "json") -> Response:
        """Every column of `EvaluationReport.to_dataframe()`."""
        job = find_job(job_id)
        if format == "xlsx":
            return Response(benchmark.report_excel(job), media_type=EXCEL)
        return JSONResponse(to_jsonable(job.report().to_dataframe().to_dict("records")))

    @app.post("/api/excel")
    def excel(data: Rows) -> Response:
        return Response(benchmark.to_excel(data.rows), media_type=EXCEL)

    def checked(action: Any, *args: Any) -> Any:
        try:
            return action(*args)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/finetune")
    def finetune_status() -> Dict[str, Any]:
        return {
            "missing": finetune.missing_libraries(),
            "gpu": finetune.gpu(),
            "models": finetune.SUGGESTED_MODELS,
            "defaults": LoRA(base_model=finetune.DEFAULT_BASE_MODEL).model_dump(),
        }

    @app.post("/api/finetune/split")
    def finetune_split(request: Split) -> Dict[str, Any]:
        train, test, dropped = checked(finetune.split, request.dataset, request.test_percent)
        return {"train": len(train), "test": len(test), "dropped": dropped}

    @app.post("/api/finetune/jsonl")
    def finetune_jsonl(request: Split) -> Response:
        return Response(checked(finetune.chat_jsonl, request.dataset, request.test_percent), media_type="application/jsonl")

    @app.get("/api/finetune/runs")
    def finetune_runs() -> List[Dict[str, Any]]:
        return to_jsonable(finetune.list_runs())

    @app.post("/api/finetune/runs")
    def start_finetune(request: Training) -> Dict[str, Any]:
        with _training_lock:
            return to_jsonable(checked(finetune.start, request.name, request.dataset, request.test_percent, request.training.model_dump()))

    @app.post("/api/finetune/runs/{name}/stop")
    def stop_finetune(name: str) -> Dict[str, Any]:
        checked(finetune.stop, name)
        return {}

    @app.post("/api/compare")
    def compare(request: CompareRequest) -> Dict[str, Any]:
        a, b = request.a, request.b
        return compare_results(a.cypher, a.rows, b.cypher, b.rows)

    static = static_dir or STATIC_DIR
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    return app
