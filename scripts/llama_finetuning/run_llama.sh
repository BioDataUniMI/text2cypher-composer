#!/usr/bin/env bash
# Llama-3.1-8B on twt2C, fin2C and bio2C: evaluate the base model, fine-tune it on question/Cypher
# pairs only (classic fine-tuning), evaluate the fine-tuned model, compare the two.
# Finished steps are skipped or resumed on rerun. A failing dataset does not stop the others.
# Needs NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD and T2C_DATA: see README.md.
# Usage: ./run_llama.sh [dataset ...]
set -uo pipefail
: "${NEO4J_URI:?}" "${NEO4J_USERNAME:?}" "${NEO4J_PASSWORD:?}" "${T2C_DATA:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
export LLAMA_FT_ROOT=${LLAMA_FT_ROOT:-$PWD} PYTHONUNBUFFERED=1
P=${PYTHON:-python3}; O=$LLAMA_FT_ROOT/out
step() { echo "[$(date '+%F %T')] $*"; "$@"; }
main_result() {
    local d=$1 A=$O/$1/lora_classic S=$O/$1/sft_classic
    mkdir -p "$O/$d"
    [ -s "$S.jsonl" ] || { step $P "$HERE/llama_build.py" --dataset "$d" --out "$S.tmp" && mv "$S.tmp" "$S.jsonl"; } || return 1
    step $P "$HERE/llama_eval.py" --dataset "$d" --techniques vanilla Schema+RAG+O --out "$O/$d/base" || return 1
    if [ ! -s "$A/training_args.json" ]; then
        step $P "$HERE/llama_train.py" --data "$S.jsonl" --out "$A" --measure || return 1
        step $P "$HERE/llama_train.py" --data "$S.jsonl" --out "$A" || return 1
    fi
    step $P "$HERE/llama_eval.py" --dataset "$d" --techniques vanilla Schema+RAG+O --adapter "$A" --out "$O/$d/ft_classic" || return 1
    local t; for t in vanilla Schema+RAG+O; do
        step $P "$HERE/compare.py" --before "$O/$d/base/$t" --after "$O/$d/ft_classic/$t" --train "$S.jsonl" || return 1
    done
}
[ $# -gt 0 ] || set -- twt2c fin2c bio2c
BAD=0
for d in "$@"; do
    if main_result "$d"; then echo "DONE $d"; else BAD=1; echo "FAILED $d"; fi
done
exit $BAD
