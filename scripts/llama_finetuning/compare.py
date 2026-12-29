"""Before/after LoRA on the same questions, and on those whose query template was never seen in training."""
import argparse
import json
from math import comb
from pathlib import Path

import pandas as pd

from t2c_data import template_of


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--train", required=True, help="the JSONL used for training")
    a = p.parse_args()
    x, y = (pd.read_pickle(Path(d) / "results.pkl") for d in (a.before, a.after))
    if x["question"].tolist() != y["question"].tolist():
        raise SystemExit("The two runs do not have the same questions in the same order")
    seen = {template_of(json.loads(line)["cypher"]) for line in Path(a.train).read_text(encoding="utf-8").splitlines()}
    new = ~x["gold_cypher"].map(template_of).isin(seen)
    for name, m in (("all", new | True), ("template never seen in training", new)):
        b, c = x[m]["pass@1"].astype(bool), y[m]["pass@1"].astype(bool)
        gain, loss = int((~b & c).sum()), int((b & ~c).sum())
        print(f"{name}: n={len(b)} before {b.mean():.3f} after {c.mean():.3f} "
              f"(+{gain} -{loss}, p={mcnemar(gain, loss):.3f}) "
              f"coverage {x[m]['coverage'].mean():.3f} -> {y[m]['coverage'].mean():.3f}")


if __name__ == "__main__":
    main()
