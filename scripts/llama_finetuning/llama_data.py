"""Benchmark data: schema, RAG examples and prompts, identical in training and evaluation.

T2C_DATA is the folder with the test sets and RAG datasets, LLAMA_FT_ROOT the working folder
(see README.md).
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

from t2c_data import load_test, open_rag
from text2cypher_composer.prompts import get_prompt_template
from text2cypher_composer.schema import format_schema, get_structured_schema
from text2cypher_composer.schema_modes import exact_match_prune

DATA = Path(os.environ.get("T2C_DATA", "data"))
ROOT = Path(os.environ.get("LLAMA_FT_ROOT", "."))

# Full enhanced schema and full example outputs.
# Unused options: enhanced=False and masks (reduced schema), output_chars (cut each example's output).
CONFIG = {
    "twt2c": dict(db="rttt2c", collection="twt2c_nomic_clean_full", n_test=250, enhanced=True, masks=None,
                  output_chars=None, schema=ROOT / "twt2c_schema.pkl"),
    "fin2c": dict(db="bloomt2c", collection="fin2c_nomic_full", n_test=150, enhanced=True, masks=None,
                  output_chars=None, schema=ROOT / "fin2c_schema.pkl"),
    "bio2c": dict(db="mirnakgt2c", collection="bio2c_nomic_full", n_test=250, enhanced=True, masks=None,
                  output_chars=None, schema=ROOT / "bio2c_schema_enhanced.pkl"),
}


class Benchmark:
    def __init__(self, name, n_results=3):
        self.name, self.cfg = name, CONFIG[name]
        self.graph = open_read_graph(self.cfg["db"])
        self.test = load_test(DATA / f"{name}_test_set_from_vanilla_minimal.csv")
        if len(self.test) != self.cfg["n_test"]:
            raise SystemExit(f"{name}: {len(self.test)} test questions instead of {self.cfg['n_test']}")
        self.rag = open_rag(DATA / f"{name}_rag_without_test_from_vanilla", self.cfg["collection"], n_results)
        self.structured = pinned_schema(self.graph, self.cfg["schema"], self.cfg["enhanced"])
        self.masks = json.loads(Path(self.cfg["masks"]).read_text(encoding="utf-8")) if self.cfg["masks"] else None

    def schema_text(self, question):
        """Fixed schema, or pruned with ner_exact_match using questions masked beforehand."""
        s = self.structured
        if self.masks is not None:
            s = exact_match_prune(s, self.masks[question.strip()])
        return format_schema(s, self.cfg["enhanced"])

    def examples_text(self, sources, questions, with_output):
        parts = []
        for source, question in zip(sources, questions):
            cypher = self.rag._cypher_file(source).read_text(encoding="utf-8").strip()
            parts.append(f"[Query natural language] {question}\n[Query Cypher] {cypher}\n")
            if with_output:
                out = self.rag._output_file(source).read_text(encoding="utf-8").strip()
                limit = self.cfg["output_chars"]
                parts.append(f"[Output Neo4j] {out if limit is None or len(out) <= limit else out[:limit] + '...'}\n")
            parts.append("\n")
        return "".join(parts)

    def retrieve(self, question, with_output, n_results=None):
        """Replaces RAGDataset.retrieve_examples: same examples, with the optional output cut."""
        r = self.rag.collection.query(query_embeddings=[self.rag.embedder.embed_query(question)],
                                      n_results=n_results or self.rag.n_results,
                                      include=["documents", "metadatas", "distances"])
        sources = [m["source"] for m in r["metadatas"][0]]
        return {"examples_text": self.examples_text(sources, r["documents"][0], with_output),
                "example_ids": sources, "example_distances": r["distances"][0]}


def messages(technique, **values):
    return [{"role": "user" if m["role"] == "human" else m["role"], "content": m["content"].format(**values)}
            for m in get_prompt_template(technique)]


def open_read_graph(database):
    """Read-only sessions with a timeout: the queries are written by a model that can get them wrong."""
    from langchain_community.graphs import Neo4jGraph

    graph = Neo4jGraph(url=os.environ["NEO4J_URI"], username=os.environ["NEO4J_USERNAME"],
                       password=os.environ["NEO4J_PASSWORD"], database=database, timeout=120, refresh_schema=False)
    session = graph._driver.session
    graph._driver.session = lambda **kw: session(**{**kw, "default_access_mode": "READ"})
    return graph


def pinned_schema(graph, path, enhanced):
    """Neo4j samples the graph to build the enhanced schema: extract it once, then reread it from file."""
    path = Path(path)
    if not path.exists():
        structured = get_structured_schema(graph, is_enhanced=enhanced, sample=1000)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(structured))
    return pickle.loads(path.read_bytes())
