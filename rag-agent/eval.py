"""Evaluation harness. Reports retrieval hit@k, answer correctness, faithfulness, abstention accuracy, latency.

Examples:
  python eval.py --retrieval-only --tag baseline_vector          # fast, no LLM needed
  python eval.py --mode agent --tag agent_vector
  python eval.py --mode baseline --hybrid --rerank --tag baseline_hybrid_rerank
  python eval.py --mode agent --limit 10 --no-judge              # quick smoke test
"""
import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

import config
import llm
from agent import is_abstain, run_agent, run_baseline
from retrieval import Retriever

JUDGE_CORRECT = """You are grading an answer against a reference answer.
Question: {q}
Reference answer: {ref}
Candidate answer: {ans}
Is the candidate factually consistent with the reference and does it convey the reference's key point?
Reply with JSON only: {{"correct": true}} or {{"correct": false}}"""

JUDGE_FAITH = """You are checking whether an answer is supported by the given context.
Context:
{ctx}

Answer: {ans}
Is every factual claim in the answer supported by the context?
Reply with JSON only: {{"faithful": true}} or {{"faithful": false}}"""


def judge(prompt, key):
    try:
        out = llm.chat([{"role": "user", "content": prompt}])["content"]
        return bool(json.loads(re.search(r"\{.*?\}", out, re.S).group())[key])
    except Exception:
        return None  # unparseable judgment: excluded from the metric


def hit(results, row):
    try:
        page = int(row["source_page"])
    except (ValueError, KeyError, TypeError):
        page = None
    return any(r["source"] == row["source_file"] and (page is None or r["page"] == page) for r in results)


def pct(vals):
    vals = [v for v in vals if v is not None]
    return round(100 * sum(vals) / len(vals), 1) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.csv")
    ap.add_argument("--mode", choices=["agent", "baseline"], default="agent")
    ap.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge (correctness/faithfulness)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.questions, encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    retriever = Retriever(args.collection)
    runner = run_agent if args.mode == "agent" else run_baseline

    out_rows = []
    for n, row in enumerate(rows, 1):
        answerable = row.get("answerable", "yes").strip().lower() != "no"
        rec = {"question": row["question"], "answerable": answerable}

        direct = retriever.search(row["question"], k=args.k, hybrid=args.hybrid, rerank=args.rerank)
        rec["hit"] = hit(direct, row) if answerable else None

        if not args.retrieval_only:
            t0 = time.time()
            res = runner(row["question"], retriever, k=args.k, hybrid=args.hybrid, rerank=args.rerank)
            rec["latency_s"] = round(time.time() - t0, 2)
            rec["answer"] = res["answer"]
            rec["n_searches"] = len(res["searches"])
            rec["abstained"] = is_abstain(res["answer"])
            rec["correct"] = rec["faithful"] = None
            if answerable and not rec["abstained"] and not args.no_judge:
                rec["correct"] = judge(JUDGE_CORRECT.format(
                    q=row["question"], ref=row["expected_answer"], ans=res["answer"]), "correct")
                ctx = "\n---\n".join(r["text"] for r in res["retrieved"])[:6000]
                rec["faithful"] = judge(JUDGE_FAITH.format(ctx=ctx, ans=res["answer"]), "faithful")
            elif answerable and rec["abstained"]:
                rec["correct"] = False
        out_rows.append(rec)
        print(f"[{n}/{len(rows)}] hit={rec['hit']} correct={rec.get('correct')} :: {row['question'][:70]}")

    ans_rows = [r for r in out_rows if r["answerable"]]
    unans_rows = [r for r in out_rows if not r["answerable"]]
    summary = {
        "tag": args.tag, "mode": "retrieval" if args.retrieval_only else args.mode,
        "collection": args.collection, "k": args.k, "hybrid": args.hybrid, "rerank": args.rerank,
        "n": len(out_rows), "hit@k": pct([r["hit"] for r in ans_rows]),
    }
    if not args.retrieval_only:
        summary.update({
            "correct": pct([r["correct"] for r in ans_rows]),
            "faithful": pct([r["faithful"] for r in ans_rows]),
            "abstain_acc": pct([r["abstained"] for r in unans_rows]),
            "false_abstain": pct([r["abstained"] for r in ans_rows]),
            "avg_latency_s": round(statistics.mean(r["latency_s"] for r in out_rows), 2) if out_rows else None,
        })
    print("\nSUMMARY:", json.dumps(summary, indent=2))

    Path("eval/runs").mkdir(parents=True, exist_ok=True)
    with open(f"eval/runs/{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in out_rows for k in r}))
        w.writeheader()
        w.writerows(out_rows)

    cols = ["tag", "mode", "collection", "k", "hybrid", "rerank", "n", "hit@k", "correct",
            "faithful", "abstain_acc", "false_abstain", "avg_latency_s"]
    md = Path("eval/results.md")
    if not md.exists():
        md.write_text("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n", encoding="utf-8")
    with md.open("a", encoding="utf-8") as f:
        f.write("| " + " | ".join(str(summary.get(c, "-")) for c in cols) + " |\n")
    print("Appended to eval/results.md")


if __name__ == "__main__":
    main()
