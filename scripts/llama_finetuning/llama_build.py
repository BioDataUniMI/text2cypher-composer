"""Training file: prompts and gold Cypher, without the test questions and test Cypher.

With vanilla (classic fine-tuning) the prompt contains only the question.
"""
import argparse
import json

from llama_data import Benchmark, messages
from t2c_data import norm_cypher, norm_question


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--technique", default="vanilla")
    a = p.parse_args()
    b = Benchmark(a.dataset)
    test_q = {norm_question(q) for q in b.test["question"]}
    test_c = {norm_cypher(c) for c in b.test["cypher"]}
    got = b.rag.collection.get(include=["documents", "metadatas"])
    pool = {m["source"]: (d, b.rag._cypher_file(m["source"]).read_text(encoding="utf-8").strip())
            for d, m in zip(got["documents"], got["metadatas"])}
    leaked = {s for s, (q, c) in pool.items() if norm_question(q) in test_q or norm_cypher(c) in test_c}
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for source, (question, cypher) in pool.items():
            if source in leaked:
                continue
            if a.technique == "vanilla":
                f.write(json.dumps({"source": source, "cypher": cypher, "messages": messages("vanilla", question=question)},
                                   ensure_ascii=False) + "\n")
                n += 1
                continue
            near = b.rag.collection.query(query_embeddings=[b.rag.embedder.embed_query(question)],
                                          n_results=min(b.rag.n_results + 30, len(pool)), include=["metadatas"])
            # Never the question itself or a copy of it among the examples: the model would learn to copy.
            ids = [s for s in (m["source"] for m in near["metadatas"][0]) if s not in leaked
                   and norm_question(pool[s][0]) != norm_question(question)
                   and norm_cypher(pool[s][1]) != norm_cypher(cypher)][:b.rag.n_results]
            text = b.examples_text(ids, [pool[s][0] for s in ids], a.technique.endswith("+O"))
            f.write(json.dumps({"source": source, "example_ids": ids, "cypher": cypher, "messages": messages(
                a.technique, question=question, enhanced_schema=b.schema_text(question), examples=text)},
                ensure_ascii=False) + "\n")
            n += 1
    print(f"{a.dataset}: pool {len(pool)}, dropped because in the test set {len(leaked)}, written {n}")


if __name__ == "__main__":
    main()
