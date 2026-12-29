"""Evaluate base or fine-tuned Llama on one or more prompts, one question at a time. Rerun to resume."""
import argparse
import json
import pickle
import time
from pathlib import Path

import pandas as pd
import text2cypher_composer.core as composer_core
from text2cypher_composer import evaluate_technique
from text2cypher_composer.validation import CypherValidationReport

from llama_common import DEFAULT_MODEL, DEFAULT_REVISION, as_runnable, load_model, load_tokenizer
from llama_data import Benchmark


def evaluate(b, llm, log, technique, out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    cfg_file = out / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != cfg:
        raise SystemExit(f"{out} holds a run with different parameters")
    cfg_file.write_text(json.dumps(cfg, indent=2))
    uses_schema, uses_rag = technique.startswith("Schema"), "RAG" in technique
    frames = []
    for i, idx in enumerate(b.test.index, 1):
        f = out / f"q_{idx}.pkl"
        if f.exists():
            row = pickle.loads(f.read_bytes())
        else:
            t = time.time()
            row = evaluate_technique(b.test.loc[[idx]], llm, b.graph, technique, dataset=b.rag if uses_rag else None,
                                     schema_mode="enhanced" if uses_schema else None, k=1).to_dataframe()
            row["seconds"] = time.time() - t
            row["new_tokens"], row["hit_limit"], row["raw_answer"] = (log[-1][k] for k in ("new_tokens", "hit_limit", "raw"))
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(row))
            tmp.replace(f)
        frames.append(row)
        if i % 25 == 0:
            print(f"{technique} {i}/{len(b.test)}", flush=True)
    res = pd.concat(frames, ignore_index=True)
    res.to_pickle(out / "results.pkl")
    summary = {"n": len(res), "pass@1": float(res["pass@1"].mean()), "coverage": float(res["coverage"].mean()),
               "jaccard": float(res["jaccard"].mean()), "jaro_winkler": float(res["jaro_winkler"].mean()),
               "execution_errors": int((~res["executed"].astype(bool)).sum()),
               "answers_at_token_limit": int(res["hit_limit"].sum()),
               "answers_ended_by_model": int(res["raw_answer"].str.endswith("<|end_of_text|>").sum()),
               "mean_seconds": float(res["seconds"].mean())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(technique, json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--techniques", nargs="+", default=["Schema+RAG+O"])
    p.add_argument("--out", required=True, help="one subfolder per prompt")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--adapter")
    p.add_argument("--max-new-tokens", type=int, default=512)
    a = p.parse_args()
    b = Benchmark(a.dataset)
    composer_core.validate_cypher = lambda graph, cypher: CypherValidationReport(True, [], 1.0, [], None, [])
    composer_core.resolve_schema_text = lambda graph, mode, question, **kw: b.schema_text(question)
    b.rag.retrieve_examples = b.retrieve
    tok = load_tokenizer(a.model, a.revision)
    log = []
    llm = as_runnable(load_model(a.model, a.revision, a.adapter), tok, max_new_tokens=a.max_new_tokens, log=log)
    for technique in a.techniques:
        evaluate(b, llm, log, technique, Path(a.out) / technique, {**vars(a), "techniques": technique})


if __name__ == "__main__":
    main()
