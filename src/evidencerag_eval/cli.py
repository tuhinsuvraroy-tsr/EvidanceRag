"""Command-line interface for the evaluation framework.

  evidencerag-eval validate  BENCHMARK.jsonl
  evidencerag-eval run       CONFIG.yaml [CONFIG.yaml ...]
  evidencerag-eval compare   RUN_A RUN_B [--metric recall@5]
  evidencerag-eval rating-sheet RUN_ID            # CSV for human judgement of answers
  evidencerag-eval ratings   RATINGS.csv          # aggregate filled-in human ratings
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from evidencerag_eval import metrics as M
from evidencerag_eval.benchmark import load_benchmark
from evidencerag_eval.runner import RESULTS_DIR, load_config, run_experiment

RUBRIC = ["correctness_0_2", "faithfulness_0_2", "completeness_0_2", "citation_support_0_2"]


def _load_rows(run_id: str) -> dict[str, dict]:
    path = RESULTS_DIR / run_id / "per_question.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def cmd_validate(args) -> int:
    bench = load_benchmark(args.benchmark)
    cats: dict[str, int] = {}
    for q in bench.questions:
        cats[q.category] = cats.get(q.category, 0) + 1
    print(f"{bench.header.name} v{bench.header.version} [{bench.header.status}]: {len(bench.questions)} questions")
    print(f"  categories: {cats}")
    print(f"  splits: dev={len(bench.select('dev'))} test={len(bench.select('test'))}")
    print(f"  human-verified: {bench.verified_fraction:.0%}")
    return 0


def cmd_run(args) -> int:
    for path in args.configs:
        out = run_experiment(load_config(path))
        summary = json.loads((out / "summary.json").read_text())
        print(f"{out}  ({summary['result_kind']})")
        for name in ("recall@5", "mrr", "ndcg@5"):
            ci = summary["retrieval"].get(name)
            if ci and ci["mean"] is not None:
                print(f"  {name:10s} {ci['mean']:.3f}  [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
    return 0


def cmd_compare(args) -> int:
    a, b = _load_rows(args.run_a), _load_rows(args.run_b)
    ids = [qid for qid in a if qid in b and a[qid]["answerable"] and args.metric in a[qid]]
    if not ids:
        print("No common answerable questions with that metric.", file=sys.stderr)
        return 1
    result = M.paired_bootstrap_diff([a[i][args.metric] for i in ids], [b[i][args.metric] for i in ids])
    print(f"{args.metric}: B − A = {result['mean_diff']:+.3f}  95% CI [{result['ci_low']:+.3f}, {result['ci_high']:+.3f}]"
          f"  (n={result['n']}, share of resamples with B ≤ A: {result['p_b_not_better']:.3f})")
    print("Conclusion: " + ("the interval excludes 0 — a measurable difference on this benchmark."
                            if result["ci_low"] > 0 or result["ci_high"] < 0
                            else "the interval includes 0 — no reliable difference on this benchmark."))
    return 0


def cmd_rating_sheet(args) -> int:
    rows = _load_rows(args.run_id)
    out = RESULTS_DIR / args.run_id / "human_ratings.csv"
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "question", "answerable", "status", "answer", "citations", *RUBRIC, "rater", "notes"])
        for row in rows.values():
            gen = row.get("generation") or {}
            writer.writerow([row["id"], row["question"], row["answerable"], gen.get("status"), gen.get("answer"),
                             json.dumps(gen.get("citations")), *[""] * len(RUBRIC), "", ""])
    print(f"Wrote {out}. Fill the 0–2 rubric columns by reading each answer against the cited pages.")
    return 0


def cmd_ratings(args) -> int:
    with open(args.csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if any(r.get(c) for c in RUBRIC)]
    if not rows:
        print("No rated rows found.", file=sys.stderr)
        return 1
    print(f"Human ratings ({len(rows)} answers, raters: {sorted({r['rater'] for r in rows if r['rater']})}):")
    for column in RUBRIC:
        values = [int(r[column]) / 2 for r in rows if r[column].strip()]
        ci = M.bootstrap_ci(values)
        print(f"  {column:22s} {ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]  (n={ci['n']}, scaled 0–1)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evidencerag-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate")
    p.add_argument("benchmark")
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("run")
    p.add_argument("configs", nargs="+")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--metric", default="recall@5")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("rating-sheet")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_rating_sheet)
    p = sub.add_parser("ratings")
    p.add_argument("csv")
    p.set_defaults(func=cmd_ratings)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
