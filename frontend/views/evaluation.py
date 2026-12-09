"""Evaluation dashboard: read-only view of experiment runs produced by `evidencerag-eval run`."""

from __future__ import annotations

import api_client as api
import pandas as pd
import streamlit as st
import ui

ui.header("Evaluation", "Experiment runs from the evaluation framework. Every number shows its 95% bootstrap "
          "interval.", eyebrow="Measurement")

try:
    runs = api.evaluation_runs()
except api.ApiError as exc:
    ui.show_api_error(exc)
    st.stop()

if not runs:
    st.info("No evaluation runs yet. Run `evidencerag-eval run evaluation/configs/<config>.yaml`.",
            icon=":material/science:")
    st.stop()


def mean(ci: dict | None) -> float | None:
    return ci.get("mean") if ci else None


def short_kind(kind: str) -> str:
    return "Synthetic" if "SYNTHETIC" in kind else "Preliminary" if "PRELIMINARY" in kind else "Measured"


def fmt_ci(ci: dict | None) -> str:
    if not ci or ci.get("mean") is None:
        return "—"
    return f"{ci['mean']:.3f}  [{ci['ci_low']:.2f}–{ci['ci_high']:.2f}]"


overview = pd.DataFrame([{
    "Run": r["run_id"],
    "Kind": short_kind(r["result_kind"]),
    "Mode": r["config"]["retrieval"]["mode"],
    "Embedder": r["embedder"]["model"],
    "Chunks": f"{r['config']['chunking']['strategy']} {r['config']['chunking']['size_tokens']}/{r['config']['chunking']['overlap_tokens']}",
    "Recall@5": mean(r["retrieval"].get("recall@5")),
    "MRR": mean(r["retrieval"].get("mrr")),
    "nDCG@5": mean(r["retrieval"].get("ndcg@5")),
    "Abstention P": (r.get("generation") or {}).get("abstention", {}).get("precision"),
    "Abstention R": (r.get("generation") or {}).get("abstention", {}).get("recall"),
} for r in runs])
st.dataframe(overview, hide_index=True, use_container_width=True,
             column_config={c: st.column_config.NumberColumn(format="%.3f")
                            for c in ["Recall@5", "MRR", "nDCG@5", "Abstention P", "Abstention R"]})
st.caption("Compare two runs statistically with `evidencerag-eval compare RUN_A RUN_B --metric recall@5`. "
           "With small benchmarks, overlapping intervals usually mean no reliable difference.")

run_id = st.selectbox("Inspect run", [r["run_id"] for r in runs])
detail = api.evaluation_run(run_id)
summary = detail["summary"]

kind = summary["result_kind"]
tone = "warn" if "SYNTHETIC" in kind or "PRELIMINARY" in kind else "ok"
st.markdown(ui.badge(kind, tone), unsafe_allow_html=True)
bench = summary["benchmark"]
st.markdown(f'<p class="er-meta">Benchmark {ui.esc(bench["name"])} v{ui.esc(bench["version"])} ({ui.esc(bench["status"])}) · '
            f'{bench["n_questions"]} questions, {bench["n_answerable"]} answerable · split {ui.esc(bench["split"])} · '
            f'{summary["corpus"]["documents"]} documents, {summary["corpus"]["chunks"]} chunks · '
            f'embedder {ui.esc(summary["embedder"]["fingerprint"])}</p>', unsafe_allow_html=True)

retrieval_tab, generation_tab, questions_tab, config_tab = st.tabs(
    ["Retrieval", "Generation & abstention", "Per question", "Configuration"])

with retrieval_tab:
    table: dict[str, dict[str, str]] = {}
    for name, ci in summary["retrieval"].items():
        metric, _, k = name.partition("@")
        label = {"hit": "Hit", "recall": "Recall", "precision": "Precision", "ndcg": "nDCG", "mrr": "MRR"}[metric]
        table.setdefault(label, {})["@" + k if k else "all ranks"] = fmt_ci(ci)
    frame = pd.DataFrame.from_dict(table, orient="index").fillna("")
    frame.index.name = "Metric"
    st.dataframe(frame, use_container_width=True)
    n = next(iter(summary["retrieval"].values()))["n"]
    st.caption(f"Mean over {n} answerable questions, with a 95% bootstrap confidence interval in brackets.")
    if summary.get("retrieval_by_category"):
        st.markdown("##### By question category")
        st.dataframe(pd.DataFrame([{"Category": k, **v} for k, v in summary["retrieval_by_category"].items()]),
                     hide_index=True, use_container_width=True)
    lat = summary["retrieval_latency_ms"]
    st.markdown(f'<p class="er-meta">Retrieval latency p50 {lat["p50"]:.0f} ms · p95 {lat["p95"]:.0f} ms</p>',
                unsafe_allow_html=True)

with generation_tab:
    gen = summary.get("generation")
    if not gen:
        st.markdown('<div class="er-note">Generation was not evaluated in this run (retrieval-only).</div>',
                    unsafe_allow_html=True)
    else:
        ab = gen["abstention"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Abstention precision", "—" if ab["precision"] is None else f"{ab['precision']:.2f}")
        c2.metric("Abstention recall", "—" if ab["recall"] is None else f"{ab['recall']:.2f}")
        c3.metric("Citation precision", "—" if mean(gen["citation_precision"]) is None else f"{mean(gen['citation_precision']):.2f}")
        c4.metric("Fabricated-citation answers", gen["fabricated_citation_answers"])
        st.markdown(f'<p class="er-meta">Status counts {gen["status_counts"]} · tokens {gen["tokens"]} · '
                    f'models {", ".join(gen["model_versions"])} · answer latency p50 {gen["latency_ms_p50"] / 1000:.1f} s</p>',
                    unsafe_allow_html=True)
        st.caption("These are rule-based metrics. Answer correctness and faithfulness require human judgement "
                   "(`evidencerag-eval rating-sheet RUN_ID`). Token-F1 is a lexical proxy and under-rates correct paraphrases.")

with questions_tab:
    per_q = pd.DataFrame([{
        "ID": q["id"], "Category": q["category"], "Answerable": q["answerable"],
        "Recall@5": q.get("recall@5"), "MRR": q.get("mrr"),
        "Status": (q.get("generation") or {}).get("status"),
        "Answer / reason": ((q.get("generation") or {}).get("answer") or (q.get("generation") or {}).get("message") or "")[:160],
        "Question": q["question"],
    } for q in detail["per_question"]])
    st.dataframe(per_q, hide_index=True, use_container_width=True,
                 column_config={"Recall@5": st.column_config.NumberColumn(format="%.2f"),
                                "MRR": st.column_config.NumberColumn(format="%.2f")})

with config_tab:
    st.json(summary["config"])
