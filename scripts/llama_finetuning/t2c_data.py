"""Shared helpers: test set (CSV or JSON), RAG pool, nomic embeddings, text normalization."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from langchain_core.embeddings import Embeddings
from text2cypher_composer import RAGDataset


def norm_question(s):
    return re.sub(r"[\W_]+", " ", str(s).lower()).strip()


def norm_cypher(s):
    """Equal up to case, whitespace, quote type and trailing semicolon."""
    return re.sub(r"\s+", "", str(s).lower().replace('"', "'")).rstrip(";")


def template_of(s):
    """The Cypher without literal values: queries with the same template differ only in values."""
    s = re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", "?", str(s))
    return norm_cypher(re.sub(r"(?<![\w.])\d+(?:\.\d+)?\b", "?", s))


def load_test(path):
    path = Path(path)
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return df.drop(columns=["true_data"], errors="ignore")


class NomicEmbeddings(Embeddings):
    """nomic-embed-text via Ollama, with its search_document/search_query prefixes."""

    def __init__(self, model="nomic-embed-text:latest"):
        from langchain_ollama import OllamaEmbeddings

        self.inner = OllamaEmbeddings(model=model)

    def embed_documents(self, texts):
        return self.inner.embed_documents(["search_document: " + t for t in texts])

    def embed_query(self, text):
        return self.inner.embed_query("search_query: " + text)


def open_rag(root, collection, n_results=3, embedder=None):
    return RAGDataset.from_root(root, collection_name=collection, n_results=n_results,
                                embedding_model=embedder or NomicEmbeddings())
