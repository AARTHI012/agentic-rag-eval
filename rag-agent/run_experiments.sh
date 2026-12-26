#!/usr/bin/env bash
# Retrieval experiments (no LLM needed). Results are appended to eval/results.md
set -e
for size in 400 800 1200; do
  python ingest.py --chunk-size $size --overlap $((size / 5)) --collection docs_c$size --reset
  python eval.py --retrieval-only --collection docs_c$size --tag chunk${size}_vector
done
# Pick your best chunk size, then compare retrieval strategies on it:
BEST=${BEST:-docs_c800}
python eval.py --retrieval-only --collection $BEST --hybrid --tag ${BEST}_hybrid
python eval.py --retrieval-only --collection $BEST --rerank --tag ${BEST}_rerank
python eval.py --retrieval-only --collection $BEST --hybrid --rerank --tag ${BEST}_hybrid_rerank
echo "Now compare agent vs baseline:  python eval.py --mode baseline --collection $BEST --tag baseline"
echo "                                python eval.py --mode agent    --collection $BEST --tag agent"
