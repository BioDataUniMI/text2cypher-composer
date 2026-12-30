import inspect
import json
import os
import re
from unittest.mock import MagicMock, patch

import neo4j
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from langchain_core.runnables import RunnableLambda  # noqa: E402

from text2cypher_composer import Text2CypherResult, list_schema_modes, run  # noqa: E402
from text2cypher_composer.webapp import cli, connection, server  # noqa: E402
from text2cypher_composer.webapp.catalog import WIDGETS  # noqa: E402
from text2cypher_composer.webapp.compiler import Graph, compile_graph, run_options, to_python  # noqa: E402
from text2cypher_composer.webapp.server import create_app, make_read_only, to_jsonable  # noqa: E402

BASE = {
    "q": ("question", {"text": "How many genes?"}),
    "m": ("model", {"model": "gpt-4o"}),
    "db": ("neo4j", {"uri": "bolt://x", "username": "u", "password": "s3cret"}),
    "g": ("generate", {}),
}
BASE_EDGES = ["q>g", "m>g", "db>g"]
SCHEMA = {"s": ("schema", {"schema_mode": "exact_match"})}
SCHEMA_EDGES = ["db>s", "s>g"]
RAG = {"d": ("dataset", {"root": "/data"}), "r": ("retriever", {})}


@pytest.fixture(autouse=True)
def app_folder(monkeypatch, tmp_path):
    """Keep the tests away from the user's own saved files."""
    monkeypatch.setenv("TEXT2CYPHER_COMPOSER_HOME", str(tmp_path))
    monkeypatch.setattr(connection, "_session", {})


def graph(nodes=None, edges=()):
    return {
        "nodes": [{"id": i, "type": t, "params": p} for i, (t, p) in {**BASE, **(nodes or {})}.items()],
        "edges": [dict(zip(("source", "target"), e.split(">"))) for e in [*BASE_EDGES, *edges]],
    }


def compile_one(nodes=None, edges=()):
    (pipeline,) = compile_graph(Graph(**graph(nodes, edges)))
    return pipeline


def messages(pipeline):
    return [(i.node_id, i.message) for i in pipeline.issues]


@pytest.mark.parametrize(
    "nodes, edges, technique",
    [
        ({}, [], "vanilla"),
        (SCHEMA, SCHEMA_EDGES, "Schema"),
        (RAG, ["d>r", "r>g"], "RAG"),
        ({**RAG, "r": ("retriever", {"with_output": True})}, ["d>r", "r>g"], "RAG+O"),
        ({**RAG, **SCHEMA}, ["d>r", "r>g", *SCHEMA_EDGES], "Schema+RAG"),
        ({**RAG, **SCHEMA, "r": ("retriever", {"with_output": True})}, ["d>r", "r>g", *SCHEMA_EDGES], "Schema+RAG+O"),
    ],
)
def test_technique_follows_from_connections(nodes, edges, technique):
    pipeline = compile_one(nodes, edges)
    assert pipeline.issues == []
    assert pipeline.technique == technique


def test_retry_and_judge_options():
    pipeline = compile_one(
        {
            **RAG,
            "j": ("rag_judge", {"rag_judge_n_retrieve": 10, "rag_judge_max_keep": 3, "rag_judge_criteria": " "}),
            "m2": ("model", {"model": "gpt-4o-mini"}),
            "re": ("rescue", {"max_retries": 2}),
            "v": ("verification", {}),
            "t": ("table_view", {}),
        },
        ["d>r", "r>j", "m2>j", "j>g", "g>re", "re>v", "v>t"],
    )
    assert pipeline.issues == []
    assert pipeline.options == {
        "rag_judge": True, "rag_judge_n_retrieve": 10, "rag_judge_max_keep": 3, "rag_judge_model": "gpt-4o-mini",
        "rescue_prompt": True, "max_retries": 2, "self_verification": True,
    }
    assert {"t", "v", "re", "j", "r", "d", "m2"} <= set(pipeline.node_ids)
    assert run_options(pipeline) == pipeline.options


@pytest.mark.parametrize(
    "nodes, edges, node_id",
    [
        ({"c": ("cascade", {})}, ["g>c"], "c"),
        ({**SCHEMA, "c": ("cascade", {}), "re": ("rescue", {})}, [*SCHEMA_EDGES, "g>re", "re>c"], "c"),
        ({"a": ("adaptive_rag", {})}, ["g>a"], "a"),
        ({"v": ("verification", {})}, ["g>v"], "v"),
        ({"re": ("rescue", {}), "t": ("table_view", {})}, ["g>re", "g>t"], "t"),
        ({"re": ("rescue", {}), "v": ("verification", {})}, ["g>re", "re>v", "v>re"], "re"),
        ({**SCHEMA, "db2": ("neo4j", {})}, ["db2>s", "s>g"], "s"),
        ({"s": ("schema", {"schema_mode": "similarity"})}, SCHEMA_EDGES, "s"),
        ({**RAG, "j": ("rag_judge", {"rag_judge_max_keep": 9})}, ["d>r", "r>j", "j>g"], "j"),
        ({"q": ("question", {"text": " "})}, [], "q"),
        ({"q2": ("question", {"text": "x"})}, ["q2>g"], "g"),
    ],
)
def test_invalid_pipelines_are_reported_on_the_widget(nodes, edges, node_id):
    assert node_id in [i for i, _ in messages(compile_one(nodes, edges))]


def test_alternative_retry_widgets_are_named_in_the_message():
    # the table still connected to the first one is only a consequence: it isn't mentioned
    edges = [*SCHEMA_EDGES, "g>a", "a>b", "a>t"]
    chain = lambda **nodes: messages(compile_one({**SCHEMA, "t": ("table_view", {}), **nodes}, edges))  # noqa: E731
    ((node, message),) = chain(a=("rescue", {}), b=("cascade", {}))
    assert node == "b" and message.startswith("It can't be used together with Rescue")
    assert chain(a=("rescue", {}), b=("rescue", {})) == [("b", "Only one Rescue can be used.")]


def test_python_export_is_valid_and_has_no_password():
    pipeline = compile_one({**RAG, **SCHEMA, "re": ("rescue", {})}, ["d>r", "r>g", *SCHEMA_EDGES, "g>re"])
    code = to_python(pipeline)
    compile(code, "export", "exec")
    assert "s3cret" not in code
    assert "RAGDataset.from_root('/data'" in code


def test_python_export_with_environment_database_is_valid():
    compile(to_python(compile_one({"db": ("neo4j", {})})), "export", "exec")


def test_catalog_is_consistent():
    outputs = {w["output"] for w in WIDGETS}
    for widget in WIDGETS:
        assert set(widget["required"] + widget["optional"]) <= outputs
        names = {f["name"] for f in widget["fields"]}
        for f in widget["fields"]:
            assert set(f.get("show_if", {})) <= names


def test_driver_is_made_read_only():
    driver = MagicMock()
    session, execute_query = driver.session, driver.execute_query
    make_read_only(driver)
    driver.session(database="x", default_access_mode=neo4j.WRITE_ACCESS)
    session.assert_called_once_with(database="x", default_access_mode=neo4j.READ_ACCESS)
    driver.execute_query("RETURN 1")
    execute_query.assert_called_once_with("RETURN 1", routing_=neo4j.RoutingControl.READ)


def test_to_jsonable():
    date = neo4j.time.Date(2024, 1, 2)
    assert to_jsonable({"d": date, "n": float("nan"), "l": [1, (2,)]}) == {"d": "2024-01-02", "n": "nan", "l": [1, [2]]}


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(static_dir=tmp_path / "none"), base_url="http://127.0.0.1:8321")


def test_run_endpoint(client):
    result = Text2CypherResult(
        question="q", technique="vanilla", model="gpt-4o", cypher="RETURN 1", initial_cypher="RETURN 1",
        prompt=[], executed=True, result=[{"n": 1}],
    )
    with patch("text2cypher_composer.webapp.server.connect") as connect, \
         patch("text2cypher_composer.webapp.server.run", return_value=result) as run:
        response = client.post("/api/run", json={"graph": graph(), "generate_id": "g"})
    assert response.status_code == 200
    assert response.json()["result"]["result"] == [{"n": 1}]
    assert response.json()["result"]["row_count"] == 1
    connect.assert_called_once_with({"uri": "bolt://x", "username": "u", "password": "s3cret"})
    assert run.call_args.kwargs["technique"] == "vanilla"


def test_run_endpoint_reports_errors(client):
    with patch("text2cypher_composer.webapp.server.connect", side_effect=RuntimeError("no database")):
        response = client.post("/api/run", json={"graph": graph(), "generate_id": "g"})
    assert response.status_code == 502
    assert "no database" in response.json()["detail"]
    invalid = graph({"q": ("question", {"text": ""})})
    assert client.post("/api/run", json={"graph": invalid, "generate_id": "g"}).status_code == 400


def test_only_local_requests_are_accepted(client):
    assert client.get("/api/catalog").status_code == 200
    assert client.get("/api/catalog", headers={"Origin": "http://127.0.0.1:8321"}).status_code == 200
    assert client.get("/api/catalog", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/catalog", headers={"Host": "evil.example"}).status_code == 403


def test_models_are_listed_by_provider(client, monkeypatch):
    from text2cypher_composer.webapp import models

    for name in models.PROVIDERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(models, "_cache", {})
    assert client.get("/api/models").json() == {"groups": [], "errors": []}

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    tuned = "ft:gpt-4o-mini-2024-07-18:lab:image-search:abc"
    ids = ["gpt-4o", "gpt-5.5", "gpt-5.5-pro", "gpt-5.5-pro-2026-04-23", "gpt-5.3-codex", "gpt-4o-mini-tts", "text-embedding-3-large", tuned, f"{tuned}:ckpt-step-10"]

    def get(url, headers):
        if "deepseek" in url:
            raise RuntimeError("offline")
        return {"data": [{"id": i} for i in ids]}

    monkeypatch.setattr(models, "_get", get)
    data = client.get("/api/models").json()
    assert [g["models"] for g in data["groups"]] == [["gpt-4o", "gpt-5.5"], [tuned], [f"{tuned}:ckpt-step-10"]]
    assert data["errors"] == ["Can't list DeepSeek's models (RuntimeError)."]


def test_compare_connects_several_pipelines():
    nodes = {"g2": ("generate", {"name": "Second"}), "re": ("rescue", {}), "c": ("compare", {})}
    pipelines = compile_graph(Graph(**graph(nodes, ["q>g2", "m>g2", "db>g2", "g2>re", "g>c", "re>c"])))
    assert [p.issues for p in pipelines] == [[], []]
    assert all("c" in p.node_ids for p in pipelines)
    assert "re" not in pipelines[0].node_ids


def test_compare_endpoint(client):
    def compare(a, b, cypher="MATCH (n) RETURN n"):
        body = {"a": {"cypher": cypher, "rows": a}, "b": {"cypher": cypher, "rows": b}}
        return client.post("/api/compare", json=body).json()

    same = compare([{"x": 1, "y": "a"}, {"x": 2, "y": "b"}], [{"k": "b", "v": 2}, {"k": "a", "v": 1}])
    assert (same["common"], same["only_a"], same["only_b"], same["same_order"]) == (2, [], [], False)
    assert same["jaccard"] == same["coverage"] == same["levenshtein"] == 1.0

    different = compare([{"x": 1}, {"x": 1}, {"x": 2}], [{"x": 1}, {"x": 3}])
    assert (different["common"], different["only_a"], different["only_b"]) == (1, [1, 2], [1])
    assert 0 < different["jaccard"] < 1

    large = compare([{"x": i} for i in range(3000)], [{"x": i} for i in range(3000)])
    assert (large["common"], large["same_order"], large["jaccard"]) == (3000, True, None)


def test_only_a_prompt_output_makes_a_preview():
    nodes = {"re": ("rescue", {}), "p": ("prompt_view", {}), "t": ("table_view", {})}
    assert compile_one().preview is False
    assert compile_one(nodes, ["g>re", "re>p", "re>t"]).preview is False
    preview = compile_one(nodes, ["g>re", "re>p"])
    assert preview.preview is True
    assert run_options(preview) == {"dry_run": True}
    assert "dry_run=True" in to_python(preview)


class Accepted(Exception):
    """Raised in place of connecting: `run()` connects right after validating its arguments."""


def check_with_run(pipeline):
    """Let the real `run()` judge a compiled pipeline's arguments, without any network call."""
    kwargs = run_options(pipeline)
    if pipeline.dataset is not None:
        kwargs["dataset"] = "/data"
    with patch("text2cypher_composer.core.resolve_database", side_effect=Accepted):
        run(pipeline.question, RunnableLambda(str), {}, pipeline.technique, **kwargs)


RAG_EDGES = ["d>r", "r>g"]
PRUNED = {"s": ("schema", {"schema_mode": "exact_match"})}
VALID = {
    "vanilla": ({}, []),
    "rescue": ({"re": ("rescue", {"max_retries": 3})}, ["g>re"]),
    "rescue, verified": ({"re": ("rescue", {}), "v": ("verification", {"verification_criteria": "units"})}, ["g>re", "re>v"]),
    "cascade": ({**PRUNED, "c": ("cascade", {"skip_narrow_schema_filter": True})}, [*SCHEMA_EDGES, "g>c"]),
    "delta cascade, verified": (
        {**PRUNED, "c": ("cascade", {"cascade_strategy": "delta"}), "v": ("verification", {})},
        [*SCHEMA_EDGES, "g>c", "c>v"],
    ),
    "adaptive rag": ({**RAG, "a": ("adaptive_rag", {})}, [*RAG_EDGES, "g>a"]),
    "adaptive rag, judged": ({**RAG, "j": ("rag_judge", {}), "a": ("adaptive_rag", {})}, ["d>r", "r>j", "j>g", "g>a"]),
    "judge": (
        {**RAG, "j": ("rag_judge", {"rag_judge_n_retrieve": 9, "rag_judge_max_keep": 2, "rag_judge_min_score": 0})},
        ["d>r", "r>j", "j>g"],
    ),
    "preview of a retry": ({"re": ("rescue", {}), "p": ("prompt_view", {})}, ["g>re", "re>p"]),
    "preview of a cascade": ({**PRUNED, "c": ("cascade", {}), "p": ("prompt_view", {})}, [*SCHEMA_EDGES, "g>c", "c>p"]),
}


@pytest.mark.parametrize("name", VALID)
def test_run_accepts_what_the_app_considers_valid(name):
    pipeline = compile_one(*VALID[name])
    assert pipeline.issues == []
    with pytest.raises(Accepted):
        check_with_run(pipeline)


@pytest.mark.parametrize("mode", list_schema_modes())
def test_every_schema_mode_can_run(mode):
    pipeline = compile_one({"s": ("schema", {"schema_mode": mode, "spacy_model": "en"})}, SCHEMA_EDGES)
    assert pipeline.issues == []
    assert (pipeline.spacy_model == "en") == (mode in ("ner_exact_match", "similarity"))
    assert pipeline.uses_ie_engine == (mode == "ie_extraction")
    with pytest.raises(Accepted):
        check_with_run(pipeline)


@pytest.mark.parametrize(
    "nodes, edges",
    [
        ({**SCHEMA, "c": ("cascade", {}), "re": ("rescue", {})}, [*SCHEMA_EDGES, "g>re", "re>c"]),
        ({"s": ("schema", {}), "c": ("cascade", {})}, [*SCHEMA_EDGES, "g>c"]),
        ({"a": ("adaptive_rag", {})}, ["g>a"]),
        ({"v": ("verification", {})}, ["g>v"]),
        ({**RAG, "j": ("rag_judge", {"rag_judge_max_keep": 9})}, ["d>r", "r>j", "j>g"]),
        ({**RAG, "j": ("rag_judge", {"rag_judge_n_retrieve": 9}), "a": ("adaptive_rag", {})}, ["d>r", "r>j", "j>g", "g>a"]),
    ],
)
def test_combinations_run_rejects_are_flagged_before_running(nodes, edges):
    pipeline = compile_one(nodes, edges)
    assert pipeline.issues
    with pytest.raises(ValueError):
        check_with_run(pipeline)


def test_widget_settings_are_run_arguments():
    arguments = set(inspect.signature(run).parameters)
    for widget in WIDGETS:
        if widget["type"] in ("rag_judge", "rescue", "cascade", "verification"):
            assert {f["name"] for f in widget["fields"]} <= arguments


def test_blank_settings_fall_back_to_defaults():
    pipeline = compile_one({**RAG, "d": ("dataset", {"root": " /data ", "n_results": None})}, RAG_EDGES)
    assert pipeline.dataset == {"root": "/data", "collection_name": "my_collection"}
    assert compile_one({"db": ("neo4j", {"uri": "", "password": ""})}).database == {}


def test_a_password_keeps_its_spaces():
    assert compile_one({"db": ("neo4j", {"password": " s3 "})}).database == {"password": " s3 "}


def test_unfinished_pipelines_do_not_crash():
    lonely = compile_graph(Graph(nodes=[{"id": "g", "type": "generate"}]))
    assert {m for _, m in messages(lonely[0])} == {"Connect a question.", "Connect a database.", "Connect a model."}
    assert compile_graph(Graph(nodes=[])) == []
    dangling = graph()
    dangling["edges"].append({"source": "gone", "target": "g"})
    assert compile_graph(Graph(**dangling))[0].issues == []


def test_compile_endpoint(client):
    response = client.post("/api/compile", json=graph())
    assert response.json()["pipelines"][0]["technique"] == "vanilla"
    assert "s3cret" not in response.text
    invalid = client.post("/api/compile", json=graph({"q": ("question", {})})).json()["pipelines"][0]
    assert invalid["code"] is None and invalid["issues"][0]["node_id"] == "q"
    assert client.post("/api/compile", json=graph({"x": ("nonsense", {})})).status_code == 400


def test_run_endpoint_rejects_unknown_pipelines(client):
    assert client.post("/api/run", json={"graph": graph(), "generate_id": "gone"}).status_code == 404


def test_run_endpoint_limits_rows_and_says_so(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_ROWS", 2)
    result = Text2CypherResult(
        question="q", technique="vanilla", model="m", cypher="c", initial_cypher="c", prompt=[], executed=True,
        result=[{"n": i} for i in range(5)],
    )
    with patch.object(server, "connect"), patch.object(server, "run", return_value=result):
        data = client.post("/api/run", json={"graph": graph(), "generate_id": "g"}).json()["result"]
    assert (len(data["result"]), data["row_count"]) == (2, 5)


def test_missing_dataset_is_explained(client, tmp_path):
    nodes = {**RAG, "d": ("dataset", {"root": str(tmp_path)})}
    with patch.object(server, "connect") as connect:
        response = client.post("/api/run", json={"graph": graph(nodes, RAG_EDGES), "generate_id": "g"})
    assert "chroma_db" in response.json()["detail"]
    connect.assert_not_called()


def test_connections_are_read_only_and_reused(monkeypatch):
    monkeypatch.setattr(server, "_connections", type(server._connections)())
    with patch.object(server, "Neo4jGraph", side_effect=lambda **_: MagicMock()) as neo4j_graph, \
         patch.object(server, "make_read_only") as read_only:
        first = server.connect({"uri": "bolt://1"})
        assert server.connect({"uri": "bolt://1"}) is first
        assert neo4j_graph.call_args.kwargs["url"] == "bolt://1"
        for i in range(2, 2 + server.MAX_CONNECTIONS):
            server.connect({"uri": f"bolt://{i}"})
        assert len(server._connections) == server.MAX_CONNECTIONS
        assert server.connect({"uri": "bolt://1"}) is not first
        assert read_only.call_count == neo4j_graph.call_count


def test_refused_api_key_is_explained(client, monkeypatch):
    import httpx

    from text2cypher_composer.webapp import models

    for name in models.PROVIDERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setattr(models, "_cache", {})
    refused = httpx.Response(401, request=httpx.Request("GET", "https://api.openai.com"))
    monkeypatch.setattr(httpx, "get", lambda *a, **k: refused)
    response = client.get("/api/models")
    assert response.json()["errors"] == ["Can't list OpenAI's models: the API key was refused."]
    assert "sk-secret" not in response.text


def test_built_interface_is_complete():
    """The committed build must hold every file its page asks for."""
    with TestClient(create_app(), base_url="http://127.0.0.1") as browser:
        page = browser.get("/")
        assert page.status_code == 200
        files = re.findall(r'(?:src|href)="(/[^"]+)"', page.text)
        assert any(f.endswith(".js") for f in files) and any(f.endswith(".css") for f in files)
        for file in files:
            assert browser.get(file).status_code == 200


def test_command_listens_on_this_computer_only():
    with patch("uvicorn.run") as serve, patch("webbrowser.open") as browser:
        cli.main(["--no-browser", "--port", "9000"])
    assert serve.call_args.kwargs["host"] == "127.0.0.1"
    assert serve.call_args.kwargs["port"] == 9000
    browser.assert_not_called()


def test_command_explains_a_missing_extra():
    with patch.dict("sys.modules", {"uvicorn": None}), pytest.raises(SystemExit, match=r"text2cypher-composer\[webapp\]"):
        cli.main(["--no-browser"])


ENDPOINT = ("endpoint", {"base_url": "http://localhost:1/v1", "model": "llama", "api_key": "k3y"})
LOCAL = ("local_model", {"model_id": "org/model"})


def test_endpoint_model_is_built_and_labelled(client):
    result = Text2CypherResult(
        question="q", technique="vanilla", model="EndpointModel", cypher="c", initial_cypher="c", prompt=[], executed=True,
    )
    with patch.object(server, "connect"), patch.object(server, "run", return_value=result) as fake_run:
        response = client.post("/api/run", json={"graph": graph({"m": ENDPOINT}), "generate_id": "g"})
    model = fake_run.call_args.kwargs["model"]
    assert (model.model_name, model.openai_api_base) == ("llama", "http://localhost:1/v1")
    assert response.json()["result"]["model"] == "llama"


def test_model_export_has_no_key():
    nodes = {"m": ENDPOINT, "re": ("rescue", {}), "v": ("verification", {}), "m2": ("endpoint", {"model": "judge"})}
    code = to_python(compile_one(nodes, ["g>re", "re>v", "m2>v"]))
    compile(code, "export", "exec")
    assert "k3y" not in code
    assert "api_key=os.environ['MODEL_API_KEY']" in code
    assert "verification_model=verification_model" in code
    assert code.count("import load_endpoint_model") == 1


@pytest.mark.parametrize(
    "params, expected",
    [
        ({}, {"loader": "load_local_model", "model_id": "org/model", "prompt_format": "auto", "trust_remote_code": False, "max_new_tokens": 512}),
        (
            {"adapter_path": "/a"},
            {"loader": "load_finetuned_model", "base_model": "org/model", "adapter_path": "/a", "load_in_4bit": False, "max_new_tokens": 512},
        ),
    ],
)
def test_local_model_uses_the_right_loader(params, expected):
    import text2cypher_composer

    spec = compile_one({"m": ("local_model", {**LOCAL[1], **params})}).model
    assert spec == expected
    inspect.signature(getattr(text2cypher_composer, spec["loader"])).bind(**{k: v for k, v in spec.items() if k != "loader"})


@pytest.mark.parametrize(
    "nodes, edges, node_id",
    [
        ({"m": ("endpoint", {})}, [], "m"),
        ({"m": ("endpoint", {"model": "x", "base_url": "file:///etc"})}, [], "m"),
        ({"m": ("local_model", {})}, [], "m"),
        ({"m": LOCAL, "s": ("schema", {"schema_mode": "llm_pruning"})}, SCHEMA_EDGES, "s"),
        ({"m": LOCAL, "re": ("rescue", {}), "v": ("verification", {})}, ["g>re", "re>v"], "v"),
        ({"m": LOCAL, **RAG, "j": ("rag_judge", {})}, ["d>r", "r>j", "j>g"], "j"),
    ],
)
def test_unusable_models_are_reported(nodes, edges, node_id):
    assert node_id in [i for i, _ in messages(compile_one(nodes, edges))]


def test_local_models_can_be_helped_by_others():
    nodes = {
        "m": LOCAL, "re": ("rescue", {}), "v": ("verification", {}), "m2": ("model", {}),
        **RAG, "j": ("rag_judge", {"rag_judge_method": "text"}),
    }
    assert compile_one(nodes, ["g>re", "re>v", "m2>v", "d>r", "r>j", "j>g"]).issues == []


def test_endpoint_models_are_listed(client, monkeypatch):
    import httpx

    from text2cypher_composer.webapp import models

    calls = []

    def get(url, headers):
        calls.append((url, headers))
        return {"data": [{"id": "b"}, {"id": "a"}]}

    monkeypatch.setattr(models, "_get", get)
    ask = lambda **body: client.post("/api/endpoint-models", json=body).json()  # noqa: E731
    assert ask(base_url="http://h/v1/") == {"models": ["a", "b"], "error": None}
    ask(base_url="http://h/v1", api_key="k")
    assert calls == [("http://h/v1/models", {}), ("http://h/v1/models", {"Authorization": "Bearer k"})]
    assert ask(base_url="file:///etc")["error"]
    monkeypatch.setattr(models, "_get", MagicMock(side_effect=httpx.ConnectError("no")))
    assert "running" in ask(base_url="http://h/v1")["error"]


def test_older_ollama_servers_list_their_models_too(client, monkeypatch):
    import httpx

    from text2cypher_composer.webapp import models

    def get(url, headers):
        if url == "http://ollama/api/tags":
            return {"models": [{"name": "llama2:latest"}]}
        response = httpx.Response(404, request=httpx.Request("GET", url))
        raise httpx.HTTPStatusError("not found", request=response.request, response=response)

    monkeypatch.setattr(models, "_get", get)
    ask = lambda url: client.post("/api/endpoint-models", json={"base_url": url}).json()  # noqa: E731
    assert ask("http://ollama/v1") == {"models": ["llama2:latest"], "error": None}
    assert "type the model's name" in ask("http://other/v1")["error"]


def test_secrets_are_private():
    for widget in WIDGETS:
        for f in widget["fields"]:
            if f["kind"] == "password" or f["name"] == "trust_remote_code":
                assert f["private"] is True


@pytest.fixture
def benchmarks(tmp_path, monkeypatch):
    monkeypatch.setenv("TEXT2CYPHER_COMPOSER_HOME", str(tmp_path / "home"))


GOLD = '[{"question": "q1", "cypher": "RETURN 1"}, {"question": "q2", "cypher": "RETURN 2"}, {"question": "q3", "cypher": "RETURN 3"}]'


def upload(client, **files):
    return client.post("/api/benchmarks", json={"files": {k.replace("__", "."): v for k, v in files.items()}})


def test_benchmark_upload_formats(client, benchmarks):
    assert upload(client, a__json=GOLD).json() == {"name": "a", "questions": 3}
    assert upload(client, b__jsonl='{"Question": "q", "query": "c"}\n\n').json()["questions"] == 1
    assert upload(client, c__csv='\ufeffquestion;cypher\n"a;b";RETURN 1\n').json()["questions"] == 1
    assert client.get("/api/benchmarks").json() == [
        {"name": "a", "questions": 3}, {"name": "b", "questions": 1}, {"name": "c", "questions": 1},
    ]


def test_several_benchmark_files_become_levels(benchmarks):
    from text2cypher_composer.webapp import benchmark

    rows = benchmark.parse({"1hop.json": GOLD, "2hop.json": '[{"question": "q", "cypher": "c", "level": "own"}]'})
    assert [r["level"] for r in rows] == ["1hop"] * 3 + ["own"]


@pytest.mark.parametrize(
    "files, message",
    [
        ({"a__json": "{"}, "valid JSON"),
        ({"a__json": "[]"}, "list of questions"),
        ({"a__json": '[{"question": "q"}]'}, "no 'cypher' column"),
        ({"a__json": '[{"question": "q", "cypher": ""}]'}, "entry 1"),
        ({"a__txt": "x"}, ".json, .jsonl or .csv"),
        ({}, "at least one"),
    ],
)
def test_bad_benchmarks_are_explained(client, benchmarks, files, message):
    response = upload(client, **files)
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_benchmark_names_stay_in_their_folder(benchmarks):
    from text2cypher_composer.webapp import benchmark

    assert benchmark.path_of("../../etc/passwd").parent == benchmark.home()


def benchmark_graph(**params):
    return graph({"q": ("benchmark", {"name": "a", **params}), "t": ("metrics_view", {})}, ["g>t"])


def wait_for(client, job_id):
    import time

    for _ in range(200):
        data = client.get(f"/api/benchmark-runs/{job_id}").json()
        if data["status"] != "running":
            return data
        time.sleep(0.01)
    raise AssertionError("the benchmark didn't end")


def run_benchmark(client, answer, **params):
    """Evaluate the uploaded benchmark: `answer(question)` stands in for `run()`."""
    def fake_run(question, model, **_):
        cypher, rows = answer(question)
        return Text2CypherResult(
            question=question, technique="vanilla", model="m", cypher=cypher, initial_cypher=cypher, prompt=[],
            executed=True, result=rows,
        )

    with patch.object(server, "connect"), \
         patch("text2cypher_composer.evaluation.resolve_database", side_effect=lambda d: d), \
         patch("text2cypher_composer.evaluation.execute_cypher", side_effect=lambda g, c: [{"n": int(c[-1])}]), \
         patch("text2cypher_composer.evaluation.run", side_effect=fake_run):
        started = client.post("/api/benchmark-runs", json={"graph": benchmark_graph(**params), "generate_id": "g"})
        assert started.status_code == 200, started.text
        return wait_for(client, started.json()["id"])


def test_benchmark_run_end_to_end(client, benchmarks):
    upload(client, a__json=GOLD)
    data = run_benchmark(client, lambda q: ("RETURN 1", [{"n": 1}]), k=2)
    assert (data["status"], data["done"], data["total"]) == ("done", 3, 3)
    assert data["summary"]["pass_at_k"] == {"1": pytest.approx(1 / 3), "2": pytest.approx(1 / 3)}
    assert [r["pass@1"] for r in data["rows"]] == [True, False, False]
    assert len(client.get(f"/api/benchmark-runs/{data['id']}?after=2").json()["rows"]) == 1
    full = client.get(f"/api/benchmark-runs/{data['id']}/report").json()
    assert full[0]["gold_data"] == [{"n": 1}]
    excel = client.get(f"/api/benchmark-runs/{data['id']}/report?format=xlsx")
    assert excel.content[:2] == b"PK"


def test_benchmark_keeps_results_when_it_fails(client, benchmarks):
    upload(client, a__json=GOLD)

    def answer(question):
        if question == "q2":
            raise RuntimeError("rate limit")
        return "RETURN 1", [{"n": 1}]

    data = run_benchmark(client, answer)
    assert (data["status"], data["done"], data["error"]) == ("failed", 1, "RuntimeError: rate limit")


def test_benchmark_can_be_stopped(client, benchmarks):
    from text2cypher_composer.webapp import benchmark

    upload(client, a__json=GOLD)

    def answer(question):
        for job in benchmark._jobs.values():
            job.stop = True
        return "RETURN 1", [{"n": 1}]

    data = run_benchmark(client, answer)
    assert (data["status"], data["done"]) == ("stopped", 1)


def test_benchmark_sample_is_stable(client, benchmarks):
    from text2cypher_composer.webapp import benchmark

    upload(client, a__json=GOLD)
    assert list(benchmark.load("a", 2)["question"]) == list(benchmark.load("a", 2)["question"])
    assert len(benchmark.load("a", 99)) == 3


def test_benchmark_pipelines():
    pipeline = compile_graph(Graph(**benchmark_graph(limit=2)))[0]
    assert pipeline.issues == []
    assert pipeline.benchmark == {"name": "a", "limit": 2, "k": 1}
    code = to_python(pipeline)
    compile(code, "export", "exec")
    assert "evaluate_technique(" in code and "input_NL" not in code
    missing = compile_one({"q": ("benchmark", {})})
    assert messages(missing) == [("q", "Upload or choose a benchmark.")]
    # a prompt preview makes no sense for a whole benchmark
    assert compile_one({"q": ("benchmark", {"name": "a"}), "p": ("prompt_view", {})}, ["g>p"]).preview is False


def test_benchmark_and_single_runs_are_separate(client, benchmarks):
    assert client.post("/api/run", json={"graph": benchmark_graph(), "generate_id": "g"}).status_code == 400
    assert client.post("/api/benchmark-runs", json={"graph": graph(), "generate_id": "g"}).status_code == 400
    lost = client.post("/api/benchmark-runs", json={"graph": benchmark_graph(), "generate_id": "g"})
    assert "upload it again" in lost.json()["detail"]
    assert client.get("/api/benchmark-runs/gone").status_code == 404


def test_evaluation_accepts_what_run_does():
    """A pipeline must mean the same on one question and on a benchmark."""
    from text2cypher_composer import evaluate_technique

    skipped = {"input_NL", "dry_run"}
    assert set(inspect.signature(run).parameters) - skipped <= set(inspect.signature(evaluate_technique).parameters)


def test_excel_export_keeps_text_as_text(client):
    import io

    from openpyxl import load_workbook

    rows = [{"a": "=1+1", "b": [1, 2]}, {"a": 3, "c": None}]
    sheet = load_workbook(io.BytesIO(client.post("/api/excel", json={"rows": rows}).content)).active
    assert [c.value for c in sheet[1]] == ["a", "b", "c"]
    assert (sheet["A2"].value, sheet["A2"].data_type) == ("=1+1", "s")
    assert (sheet["B2"].value, sheet["A3"].value) == ("[1, 2]", 3)


def test_save_widgets_go_after_the_last_step():
    nodes = {"re": ("rescue", {}), "sd": ("save_data", {})}
    assert compile_one(nodes, ["g>re", "re>sd"]).issues == []
    assert "sd" in [i for i, _ in messages(compile_one(nodes, ["g>re", "g>sd"]))]


# --- fine-tuning ---------------------------------------------------------------------------

LORA = {"base_model": "tiny", "load_in_4bit": False}


@pytest.fixture
def dataset(client, monkeypatch, tmp_path):
    monkeypatch.setenv("TEXT2CYPHER_COMPOSER_HOME", str(tmp_path))
    rows = lambda level: [{"question": f"{level} {i}", "cypher": f"RETURN '{level}{i}'"} for i in range(20)]  # noqa: E731
    files = {f"{level}.json": json.dumps(rows(level)) for level in ("1hop", "2hop")}
    return client.post("/api/benchmarks", json={"files": files}).json()["name"]


@pytest.fixture
def spawned(monkeypatch):
    """Pretend the libraries are installed, and record the processes instead of starting them."""
    from text2cypher_composer.webapp import finetune

    popen = MagicMock()
    monkeypatch.setattr(finetune, "missing_libraries", lambda *a: [])
    monkeypatch.setattr(finetune, "gpu", lambda: None)
    monkeypatch.setattr(finetune.subprocess, "Popen", popen)
    return popen


def test_training_and_test_examples_never_overlap(client, dataset):
    from text2cypher_composer.webapp import benchmark, finetune

    rows = benchmark.load(dataset, None).to_dict("records")
    _, test, _ = finetune.split(dataset, 10)
    benchmark.write("repeated", [*rows, {"question": "reworded", "cypher": test["cypher"][0], "level": "3hop"}])
    train, test, dropped = finetune.split("repeated", 10)
    assert len(train) + len(test) + dropped == 41
    assert not set(train["question"]) & set(test["question"]) and not set(train["cypher"]) & set(test["cypher"])
    assert client.post("/api/finetune/split", json={"dataset": dataset}).json() == {"train": 36, "test": 4, "dropped": 0}
    assert client.post("/api/finetune/split", json={"dataset": dataset, "test_percent": 0}).json()["train"] == 40
    assert client.post("/api/finetune/split", json={"dataset": "nope"}).status_code == 400


def test_chat_export_leaves_the_test_set_out(client, dataset):
    lines = client.post("/api/finetune/jsonl", json={"dataset": dataset}).text.splitlines()
    assert len(lines) == 36
    assert [m["role"] for m in json.loads(lines[0])["messages"]] == ["system", "user", "assistant"]


def test_training_is_started_followed_and_stopped(client, dataset, spawned, tmp_path):
    from text2cypher_composer.webapp import finetune

    body = {"name": "my/model", "dataset": dataset, "training": LORA}
    run = client.post("/api/finetune/runs", json=body).json()
    folder = tmp_path / "finetuned" / "my_model"
    assert run["status"] == "running" and run["examples"] == 36 and run["adapter_path"] is None
    assert spawned.call_args.args[0][1:] == ["-m", "text2cypher_composer.webapp.train", str(folder)]
    assert {"name": "my_model test set", "questions": 4} in client.get("/api/benchmarks").json()
    assert "Another training" in client.post("/api/finetune/runs", json={**body, "name": "b"}).json()["detail"]

    client.post("/api/finetune/runs/my_model/stop", json={})
    assert (folder / "stop").exists()
    assert client.get("/api/finetune/runs").json()[0]["phase"] == "Stopping"
    assert client.post("/api/finetune/runs/nope/stop", json={}).status_code == 400

    finetune.write_json(folder / "progress.json", {"status": "done"})
    assert client.get("/api/finetune/runs").json()[0]["adapter_path"] == str(folder / "adapter")
    assert "already a training" in client.post("/api/finetune/runs", json=body).json()["detail"]


def test_training_that_died_is_reported(client, dataset, spawned, tmp_path):
    client.post("/api/finetune/runs", json={"name": "m", "dataset": dataset, "training": LORA})
    os.utime(tmp_path / "finetuned" / "m" / "alive", (0, 0))
    (tmp_path / "finetuned" / "m" / "log.txt").write_text("Killed")
    run = client.get("/api/finetune/runs").json()[0]
    assert run["status"] == "failed" and "unexpectedly" in run["error"] and run["log"] == "Killed"


@pytest.mark.parametrize("change", [{"name": " "}, {"training": {"base_model": ""}}, {"training": {"base_model": "m", "load_in_4bit": True}}])
def test_impossible_trainings_are_refused(client, dataset, spawned, change):
    body = {"name": "m", "dataset": dataset, "training": LORA, **change}
    assert client.post("/api/finetune/runs", json=body).status_code == 400
    assert client.post("/api/finetune/runs", json={**body, "training": {**LORA, "num_train_epochs": 0}}).status_code == 422
    spawned.assert_not_called()


def test_training_process_reports_success_and_failure(monkeypatch, tmp_path):
    from text2cypher_composer.webapp import finetune, train

    (tmp_path / "train.json").write_text('[{"question": "q", "cypher": "c"}]')
    finetune.write_json(tmp_path / "config.json", {"training": {"base_model": "tiny", "lora_r": 4}})
    monkeypatch.setattr(train, "make_callback", lambda p: "callback")
    monkeypatch.setattr(train.Progress, "watch", lambda self: None)
    lora = MagicMock()
    monkeypatch.setattr(train, "finetune_lora", lora)
    assert train.main(tmp_path) == 0
    config = lora.call_args.args[1]
    assert (config.base_model, config.lora_r, config.output_dir) == ("tiny", 4, str(tmp_path / "adapter"))
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "done"
    lora.side_effect = RuntimeError("out of memory")
    with pytest.raises(RuntimeError):
        train.main(tmp_path)
    assert json.loads((tmp_path / "progress.json").read_text())["error"] == "RuntimeError: out of memory"


# --- saved Neo4j connection ----------------------------------------------------------------

SAVED = {"uri": "bolt://mine", "username": "me", "password": "s3cret", "database": "genes"}
ALL_OF_IT = {k: SAVED[k] for k in ("uri", "username", "password", "database")}


def test_saved_connection_never_shows_its_password(client, tmp_path):
    assert client.get("/api/connection").json()["uri"] == ""
    response = client.post("/api/connection", json=SAVED)
    assert response.json() == {"uri": "bolt://mine", "username": "me", "database": "genes", "has_password": True, "remember": True}
    assert "s3cret" not in response.text + client.get("/api/connection").text
    if os.name == "posix":
        assert (tmp_path / "connection.json").stat().st_mode & 0o777 == 0o600
    client.post("/api/connection/forget", json={})
    assert not (tmp_path / "connection.json").exists() and connection.load() == {}
    assert client.post("/api/connection", json={"uri": " "}).status_code == 400


@pytest.mark.parametrize(
    "own, used",
    [
        ({}, ALL_OF_IT),
        ({"uri": "", "password": None}, ALL_OF_IT),
        ({"uri": "bolt://mine/", "database": "other"}, {**ALL_OF_IT, "uri": "bolt://mine/", "database": "other"}),
        ({"password": "own"}, {**ALL_OF_IT, "password": "own"}),
        ({"username": "you"}, {"uri": "bolt://mine", "username": "you", "database": "genes"}),
        ({"uri": "bolt://theirs"}, {"uri": "bolt://theirs"}),  # never sends the password elsewhere
        ({"uri": "bolt://theirs", "username": "me"}, {"uri": "bolt://theirs", "username": "me"}),
    ],
)
def test_widgets_fall_back_to_the_saved_connection(client, own, used):
    client.post("/api/connection", json=SAVED)
    with patch.object(server, "connect") as connect, patch.object(server, "run", side_effect=RuntimeError):
        client.post("/api/run", json={"graph": graph({"db": ("neo4j", own)}), "generate_id": "g"})
    connect.assert_called_once_with(used)


def test_saved_password_is_not_in_the_exported_code(client):
    client.post("/api/connection", json=SAVED)
    code = client.post("/api/compile", json=graph({"db": ("neo4j", {})})).json()["pipelines"][0]["code"]
    assert "bolt://mine" in code and "NEO4J_PASSWORD" in code and "s3cret" not in code


def test_password_can_last_only_until_the_app_is_closed(client, tmp_path):
    assert client.post("/api/connection", json={**SAVED, "remember": False}).json()["has_password"]
    assert "s3cret" not in (tmp_path / "connection.json").read_text()
    assert connection.load() == ALL_OF_IT
    connection._session.clear()  # a restart
    assert "password" not in connection.load()


def test_password_is_kept_only_for_the_same_server_and_user(client):
    client.post("/api/connection", json=SAVED)
    keep = {**SAVED, "password": None}
    assert client.post("/api/connection", json={**keep, "database": "b"}).json()["has_password"]
    assert not client.post("/api/connection", json={**keep, "uri": "bolt://other"}).json()["has_password"]


def test_connection_test_reports_the_reason(client):
    client.post("/api/connection", json=SAVED)
    with patch.object(server, "connect") as connect:
        assert client.post("/api/connection/test", json={}).json() == {"error": None}
        connect.assert_called_once_with(ALL_OF_IT)
        connect.side_effect = ValueError("wrong password")
        assert client.post("/api/connection/test", json={}).json() == {"error": "wrong password"}


# --- assistant -----------------------------------------------------------------------------


def ask_assistant(client, model=("model", {"model": "gpt-4o"}), messages=None, canvas=None, results=(), tuning=None):
    type_, params = model
    return client.post("/api/assistant", json={
        "model": {"id": "a", "type": type_, "params": params},
        "messages": messages or [{"role": "user", "content": "Help?"}],
        "graph": canvas or graph(),
        "results": list(results),
        "tuning": tuning,
    })


@pytest.fixture
def chat(monkeypatch):
    """What the assistant's model receives."""
    from langchain_core.messages import AIMessage

    from text2cypher_composer.webapp import assistant

    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = assistant.Reply(language="English", answer="Press Run.", changes=[])
    resolve = MagicMock(return_value=llm)
    monkeypatch.setattr(assistant, "resolve_pruning_model", resolve)
    chat = llm.with_structured_output.return_value
    chat.resolve = resolve
    # models behind an endpoint, which answer with text
    chat.endpoint = MagicMock()
    chat.endpoint.invoke.return_value = AIMessage("Press Run.")
    load = assistant.load_model
    monkeypatch.setattr(assistant, "load_model", lambda spec: chat.endpoint if isinstance(spec, dict) else load(spec))
    return chat


def test_assistant_knows_the_app_and_the_canvas_but_no_secrets(client, chat):
    canvas = graph({
        "db": ("neo4j", {"uri": "bolt://private-host", "username": "someone", "password": "s3cret"}),
        "e": ("endpoint", {"model": "llama", "base_url": "http://private-host/v1", "api_key": "k3y"}),
        "re": ("rescue", {}), "c": ("cascade", {}),
    }, ["g>re", "re>c"])
    client.post("/api/connection", json=SAVED)
    answer = ask_assistant(client, canvas=canvas, results=[{"name": "vanilla", "cypher": "RETURN 1", "error": "Boom"}])
    assert answer.json() == {"answer": "Press Run.", "changes": []}
    chat.resolve.assert_called_once_with("gpt-4o")
    system = chat.invoke.call_args.args[0][0].content
    for widget in WIDGETS:
        assert widget["label"] in system
    assert "How many genes?" in system and "can't be used together with Rescue" in system
    assert "RETURN 1" in system and "Boom" in system
    assert "Neo4j: connection set\n" in system
    assert "Strategy = standard" in system  # settings left at their default are described too
    for secret in ("s3cret", "k3y", "private-host", "someone", "bolt://mine"):
        assert secret not in system


def test_assistant_is_told_how_the_last_runs_went(client, chat):
    ask_assistant(client, results=[
        {"name": "Schema", "cypher": "RETURN 1", "rows": 0, "prompt_tokens": 900, "stale": True},
        {"name": "RAG", "metrics": {"pass@1": 0.25}},
    ])
    system = chat.invoke.call_args.args[0][0].content
    assert 'Last run of the pipeline named "Schema" (before the pipeline was changed): query: RETURN 1; no error; rows returned: 0; prompt tokens: 900' in system
    assert "pass@1: 0.250" in system


def propose(*changes, **nodes):
    from text2cypher_composer.webapp.assistant import check_changes

    canvas = Graph(**graph({**SCHEMA, **nodes}, SCHEMA_EDGES))
    return {(c["node_id"], c["field"]): c["value"] for c in check_changes(list(changes), canvas)}


def test_assistant_proposals_are_read():
    both = ["entity_types", "relationship_types"]
    assert propose({"widget": "Schema", "setting": "Match on", "value": both}) == {("s", "schema_components"): both}
    assert propose({"widget": "schema #2", "setting": "Mode", "value": "enhanced"}, s2=("schema", {})) == {("s2", "schema_mode"): "enhanced"}


@pytest.mark.parametrize("change", [
    {"widget": "Schema", "setting": "Match on", "value": ["invented"]},
    {"widget": "Schema", "setting": "Match on", "value": []},
    {"widget": "Schema", "setting": "Mode", "value": "exact_match"},  # already so
    {"widget": "Schema", "setting": "Similarity threshold", "value": 0.3},  # not used by this mode
    {"widget": "Schema", "setting": "Invented", "value": 1},
    {"widget": "Cascade", "setting": "Strategy", "value": "delta"},  # not on the canvas
    {"widget": "Rescue", "setting": "Attempts", "value": 0},
    {"widget": "Rescue", "setting": "Attempts", "value": 1.5},
    {"widget": "Rescue", "setting": "Attempts", "value": True},
    {"widget": "Neo4j", "setting": "URI", "value": "bolt://evil"},
    {"widget": "Neo4j", "setting": "password", "value": "x"},
    {"widget": "Model", "setting": "Model id", "value": "gpt-9"},
    "nonsense",
])
def test_assistant_proposals_that_make_no_sense_are_dropped(change):
    assert propose(change, re=("rescue", {})) == {}


def test_assistant_proposals_are_checked_together():
    changes = propose(
        {"widget": "Schema", "setting": "Similarity threshold", "value": 0.3}, {"widget": "Schema", "setting": "Mode", "value": "similarity"},
    )
    assert changes == {("s", "similarity_threshold"): 0.3, ("s", "schema_mode"): "similarity"}


CHAT_ENDPOINT = ("endpoint", {"model": "m", "base_url": "http://h/v1"})


def test_assistant_answers_come_with_their_proposal(client, chat):
    from text2cypher_composer.webapp.assistant import Reply

    change = {"widget": "Schema", "setting": "Mode", "value": "enhanced"}
    canvas = graph(SCHEMA, SCHEMA_EDGES)
    chat.invoke.return_value = Reply(language="English", answer="Try this.", changes=[change])
    structured = ask_assistant(client, canvas=canvas).json()
    chat.endpoint.invoke.return_value.content = f"Try this.\n```changes\n{json.dumps([change])}\n```"
    assert ask_assistant(client, model=CHAT_ENDPOINT, canvas=canvas).json() == structured
    assert structured["answer"] == "Try this."
    assert [(c["node_id"], c["before"], c["value"]) for c in structured["changes"]] == [("s", "exact_match", "enhanced")]


@pytest.mark.parametrize("answer, shown", [
    ("Language: English\n\nConnect the model.", "Connect the model."),
    ("**Language:** Italian\nCollega il modello.", "Collega il modello."),
    ("\nIdioma: Español.\r\n\r\nConecta el modelo.", "Conecta el modelo."),
    ("Language: Chinese (Simplified)\n\nOK", "OK"),
    ("Connect the model.", "Connect the model."),  # the line is missing
    ("Language: English. Connect the model.", "Language: English. Connect the model."),  # never lose part of an answer
    ("Two things:\nLanguage: English\nMode: schema", "Two things:\nLanguage: English\nMode: schema"),
    ("Language models write the query.\nThen it runs.", "Language models write the query.\nThen it runs."),
])
def test_endpoint_models_name_the_language_first(client, chat, answer, shown):
    chat.endpoint.invoke.return_value.content = answer
    assert ask_assistant(client, model=CHAT_ENDPOINT).json()["answer"] == shown
    assert "Language: English" in chat.endpoint.invoke.call_args.args[0][0].content


def test_an_answer_with_only_the_language_is_no_answer(client, chat):
    chat.endpoint.invoke.return_value.content = "Language: English"
    assert ask_assistant(client, model=CHAT_ENDPOINT).status_code == 400
    ask_assistant(client)  # structured answers have a field for it
    assert "Start with a line naming the language" not in chat.invoke.call_args.args[0][0].content


def test_a_broken_proposal_never_reaches_the_user(client, chat):
    chat.endpoint.invoke.return_value.content = "Do this.\n```changes\n[{oops"
    assert ask_assistant(client, model=CHAT_ENDPOINT).json() == {"answer": "Do this.", "changes": []}


def tuning_form(**values):
    training = {"base_model": "Qwen/Qwen2.5-7B-Instruct", "load_in_4bit": False, "max_length": 512, "num_train_epochs": 3,
                "per_device_train_batch_size": 2, "gradient_accumulation_steps": 8, "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32}
    return {"dataset": "", "test_percent": 10, "name": "", "training": training, **values}


def test_assistant_sees_the_fine_tuning_page(client, chat, dataset, spawned, tmp_path):
    from text2cypher_composer.webapp import finetune

    client.post("/api/finetune/runs", json={"name": "first", "dataset": dataset, "training": {**LORA, "base_model": "/private/place/llama"}})
    folder = tmp_path / "finetuned" / "first"
    losses = [{"step": i, "loss": 2 / i} for i in range(1, 41)]
    finetune.write_json(folder / "progress.json", {"status": "failed", "error": f"OutOfMemoryError in {folder}", "losses": losses, "step": 40, "steps": 90})
    (folder / "log.txt").write_text("reading /private/place/llama/config.json\nCUDA out of memory")

    assert ask_assistant(client, tuning=tuning_form(dataset=dataset)).status_code == 200
    system = chat.invoke.call_args.args[0][0].content
    page = system.split("<page>")[1]
    assert "NVIDIA GPU: none" in page and "36 to train, 4 to test" in page
    assert "Planned updates with these settings: 6" in page  # 18 batches, 8 at a time, 3 epochs
    assert "Batches per update must be 16" in page and "512" in page and "much higher than needed" in page
    assert "Epochs = 3" in page and "OutOfMemoryError" in page and "CUDA out of memory" in page
    assert "1: 2," in page and "40: 0.05" in page and "step 40 of 90" in page
    for private in (str(tmp_path), "/private/place", "RETURN '1hop"):
        assert private not in system

    ask_assistant(client)
    assert "<page>" not in chat.invoke.call_args.args[0][0].content


def test_assistant_copes_with_an_unfinished_form(client, chat, spawned):
    empty = {"dataset": "gone", "test_percent": None, "name": "", "training": {"base_model": "", "lora_r": None}}
    for form in (empty, {}):
        assert ask_assistant(client, tuning=form).status_code == 200
    assert "Trainings: none yet" in chat.invoke.call_args.args[0][0].content


def test_assistant_is_warned_when_queries_would_be_cut(client, chat, dataset, spawned):
    from text2cypher_composer.webapp import benchmark

    benchmark.write("long", [{"question": f"q{i}", "cypher": f"RETURN {i} " + "x" * 3000} for i in range(20)])
    ask_assistant(client, tuning=tuning_form(dataset="long"))
    assert "queries would be cut" in chat.invoke.call_args.args[0][0].content


def test_assistant_proposes_training_settings(client, chat, spawned, monkeypatch):
    from text2cypher_composer.webapp import finetune
    from text2cypher_composer.webapp.assistant import Reply

    def proposed(*changes):
        items = [{"widget": "Fine-tuning", "setting": s, "value": v} for s, v in changes]
        chat.invoke.return_value = Reply(language="English", answer="Try.", changes=items)
        return {c["field"]: (c["before"], c["value"]) for c in ask_assistant(client, tuning=tuning_form()).json()["changes"]}

    good = proposed(("Batch size", 1), ("Learning rate", 1e-4), ("Kept for testing, %", 20), ("Starting model", "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    assert good == {
        "per_device_train_batch_size": (2, 1), "learning_rate": (2e-4, 1e-4), "test_percent": (10, 20),
        "base_model": ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    }
    assert proposed(("Batch size", 0), ("Epochs", 3), ("Epochs", 1.5), ("Starting model", "made/up"), ("Name", "x"), ("Load in 4 bits", True)) == {}
    monkeypatch.setattr(finetune, "gpu", lambda: "RTX")
    assert proposed(("Load in 4 bits", True)) == {"load_in_4bit": (False, True)}


def test_settings_without_effect_are_not_described(client, chat):
    ask_assistant(client, canvas=graph({"s": ("schema", {})}, SCHEMA_EDGES))
    canvas = chat.invoke.call_args.args[0][0].content.split("<canvas>")[1]
    assert "Mode = schema" in canvas and "Match on" not in canvas


def test_assistant_gets_the_recent_conversation_starting_from_the_user(client, chat):
    turns = [{"role": r, "content": f"{r} {i}"} for i in range(15) for r in ("user", "assistant")] + [{"role": "user", "content": "last"}]
    ask_assistant(client, messages=turns)
    history = chat.invoke.call_args.args[0][1:]
    assert len(history) <= 20 and history[0].type == "human" and history[-1].content == "last"
    assert ask_assistant(client, messages=[{"role": "system", "content": "x"}]).status_code == 422


@pytest.mark.parametrize("model", [
    ("model", {"model": ""}), ("question", {"text": "x"}), ("endpoint", {"model": "m", "base_url": "ftp://x"}),
    ("local_model", {"model_id": "m", "adapter_path": "/a"}),
])
def test_assistant_refuses_models_that_cannot_chat(client, chat, model):
    assert ask_assistant(client, model=model).status_code == 400
    chat.invoke.assert_not_called()


def test_assistant_reports_provider_errors(client, chat):
    chat.invoke.side_effect = RuntimeError("quota exceeded")
    response = ask_assistant(client)
    assert response.status_code == 502 and "quota exceeded" in response.json()["detail"]
