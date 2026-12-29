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
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import neo4j
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.graphs import Neo4jGraph
from pydantic import BaseModel

from ..core import run
from ..rag import RAGDataset
from .catalog import CATEGORIES, WIDGETS
from .compare import compare_results
from .compiler import MODEL_OPTIONS, Graph, Pipeline, compile_graph, run_options, to_python
from .models import PROVIDERS, list_endpoint_models, list_models, load_model, model_label

STATIC_DIR = Path(__file__).parent / "static"
MAX_ROWS = 5000
MAX_CONNECTIONS = 4
QUERY_TIMEOUT_SECONDS = 60
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class RunRequest(BaseModel):
    graph: Graph
    generate_id: str


class Endpoint(BaseModel):
    base_url: str
    api_key: str = ""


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


def execute(pipeline: Pipeline) -> Any:
    """Build the objects `pipeline` describes and hand everything to `run()`."""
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
    return run(
        input_NL=pipeline.question,
        model=load_model(pipeline.model),
        database=connect(pipeline.database),
        technique=pipeline.technique,
        **kwargs,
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
        "issues": [dataclasses.asdict(i) for i in pipeline.issues],
        "code": None if pipeline.issues else to_python(pipeline),
    }


def _compile(graph: Graph) -> Any:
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

    @app.post("/api/compile")
    def compile_(graph: Graph) -> Dict[str, Any]:
        return {"pipelines": [describe(p) for p in _compile(graph)]}

    @app.post("/api/run")
    def run_(request: RunRequest) -> Dict[str, Any]:
        pipeline = next((p for p in _compile(request.graph) if p.generate_id == request.generate_id), None)
        if pipeline is None:
            raise HTTPException(404, "No such pipeline.")
        if pipeline.issues:
            raise HTTPException(400, " ".join(i.message for i in pipeline.issues))
        started = time.perf_counter()
        try:
            result = execute(pipeline)
        except Exception as e:  # anything can fail here: LLM provider, Neo4j, missing extras
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e
        data = {**serialize_result(result), "model": model_label(pipeline.model)}
        return {"result": data, "seconds": round(time.perf_counter() - started, 2)}

    @app.post("/api/compare")
    def compare(request: CompareRequest) -> Dict[str, Any]:
        a, b = request.a, request.b
        return compare_results(a.cypher, a.rows, b.cypher, b.rows)

    static = static_dir or STATIC_DIR
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    return app
