"""Runs the PDF golden questions through the real pipeline and writes eval/results/pdf/<run_id>/.

    python -m scripts.eval_run --scope smoke            # 2 questions, to check the plumbing
    python -m scripts.eval_run --scope subset           # today's quota-sized stratified subset
    python -m scripts.eval_run --scope all              # every golden question (cached ones are free)

Re-running is safe: every LLM call is cached, so a stopped run (daily quota, 429) resumes from where
it left off and a finished one makes 0 new calls. Tuning set only: the holdout is never loaded here.
"""
import argparse
import sys

from eval import budget, report, runtime
from eval.dataset import ANSWERABLE
from eval.session import RESULTS_DIR, open_session


def pick(golden, scope):
    if scope == "all":
        return list(golden)
    subset = budget.plan(golden)["subset"]
    if scope == "subset":
        return subset
    ids = sorted(e["id"] for e in subset)
    first_answerable = next(e for e in subset if e["id"] == next(i for i in ids if i.startswith("pdf-s")))
    first_refusal = next(e for e in subset if e["id"] == next(i for i in ids if i.startswith("pdf-n")))
    return [first_answerable, first_refusal]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scope", choices=["smoke", "subset", "all"], required=True)
    parser.add_argument("--run-id", default=None, help="results folder name (default: smoke or baseline)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="MIN_RELEVANCE_SCORE for this run (default: the EvalConfig default)")
    parser.add_argument("--rewrite-skip-score", type=float, default=None,
                        help="REWRITE_SKIP_SCORE for this run (default: the EvalConfig default)")
    args = parser.parse_args(argv)
    run_id = args.run_id or ("smoke" if args.scope == "smoke" else "baseline")

    overrides = {k: v for k, v in (("threshold", args.threshold),
                                   ("rewrite_skip_score", args.rewrite_skip_score)) if v is not None}
    s = open_session(runtime.EvalConfig(**overrides))
    entries = pick(s.golden, args.scope)
    out_dir = RESULTS_DIR / run_id
    print(f"run {run_id}: {len(entries)} of {len(s.golden)} golden questions, collection {s.collection}")
    print(f"generator {s.generator_model}, judge {s.judge_model}")
    for gw in (s.app_gateway, s.judge_gateway):
        print(f"  ledger {gw.model}: today {gw.ledger.usage()} (caps {gw.ledger.max_requests} requests, {gw.ledger.max_tokens} tokens)")

    from eval.harness import run_questions

    def progress(record):
        m = record.metrics
        print(f"  {record.entry['id']:8} {record.entry['category']:12} status={record.status:14} "
              f"recall={m.get('context_recall')} correct={m.get('correctness')} "
              f"app live/cached={sum(not c['cached'] for c in s.app_gateway.calls)}/{sum(c['cached'] for c in s.app_gateway.calls)} "
              f"judge live/cached={sum(not c['cached'] for c in s.judge_gateway.calls)}/{sum(c['cached'] for c in s.judge_gateway.calls)}",
              flush=True)

    records, stopped = run_questions(entries, s.pipeline, s.frozen.pages, s.app_gateway, s.judge,
                                     raw_dir=out_dir / "raw", on_record=progress)

    summary = report.build_summary(
        run_id, s.cfg, s.collection, {"generator": s.generator_model, "judge": s.judge_model},
        s.frozen.text_hash, s.frozen.pdf_sha256, len(s.golden), records)
    summary["stopped"] = stopped
    report.write_summary(out_dir, summary)
    report.write_per_question_csv(out_dir, records)
    (out_dir / "worst.md").write_text(report.render_worst(report.worst_questions(records)), encoding="utf-8")
    (out_dir / "judge_samples.md").write_text(
        "\n".join(report.render_verdict(v) for v in report.sample_verdicts(records)), encoding="utf-8")

    live_app = sum(not c["cached"] for c in s.app_gateway.calls)
    live_judge = sum(not c["cached"] for c in s.judge_gateway.calls)
    print(f"\nfinished {len(records)}/{len(entries)} questions; new LLM calls this run: "
          f"app {live_app}, judge {live_judge}")
    for gw in (s.app_gateway, s.judge_gateway):
        print(f"  ledger {gw.model}: today {gw.ledger.usage()}")
    if stopped:
        print(f"STOPPED: {stopped}\nRe-run the same command later; cached calls are not repeated.")
        return 2
    print(f"results: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
