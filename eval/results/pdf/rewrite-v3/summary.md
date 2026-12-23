### Baseline: `rewrite-v3` (2026-12-23)

40 of 48 golden questions (simple 10, multi_part 8, vague 6, not_in_docs 13, injection 3). Collection `eval_pdf_c500_o100_hdr_onnx`; generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`. Intervals are 95% bootstrap over questions; n is the number of questions each metric applies to.

#### Overall

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 24 | 33.3% | 16.7% to 52.1% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 17 | 7.6% | 4.1% to 11.8% |
| Context precision@k, LLM-judged | 17 | 35.3% | 23.5% to 48.8% |
| Context average precision (rank-weighted), LLM-judged | 17 | 65.7% | 51.2% to 79.4% |
| Context contains expected information (judge) | 24 | 58.3% | 37.5% to 79.2% |
| Faithfulness (supported claims / claims) | 16 | 96.7% | 93.1% to 99.5% |
| Answer correctness (0 / 0.5 / 1) | 24 | 0.54 | 0.38 to 0.71 |
| Answer relevancy (0-1) | 24 | 0.67 | 0.46 to 0.83 |
| Answer rate (answerable questions) | 24 | 66.7% | 45.8% to 83.3% |
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 10 | 35.8% | 19.1% to 54.9% |
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 40 | 82.5% | 70.0% to 95.0% |
| Latency: rewrite | 40 | 690 ms | 580 ms to 797 ms |
| Latency: retrieve | 40 | 976 ms | 860 ms to 1,100 ms |
| Latency: rerank | 40 | 6,792 ms | 5,825 ms to 7,753 ms |
| Latency: generate | 40 | 457 ms | 279 ms to 625 ms |
| Latency: total | 40 | 8,915 ms | 7,779 ms to 9,998 ms |
| Context tokens (estimate, ~4 chars/token) | 40 | 518 | 334 to 699 |

#### simple (n = 10)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 10 | 55.0% | 25.0% to 80.0% |
| Context precision, deterministic (lower bound) | 6 | 16.7% | 13.3% to 20.0% |
| Context precision@k, LLM-judged | 6 | 20.0% | 13.3% to 28.3% |
| Context average precision (rank-weighted), LLM-judged | 6 | 72.5% | 48.4% to 96.0% |
| Context contains expected information (judge) | 10 | 60.0% | 30.0% to 90.0% |
| Faithfulness (supported claims / claims) | 6 | 95.8% | 87.5% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 10 | 0.55 | 0.30 to 0.80 |
| Answer relevancy (0-1) | 10 | 0.60 | 0.30 to 0.90 |
| Answer rate (answerable questions) | 10 | 60.0% | 30.0% to 90.0% |
| Citation accuracy (cited pages in expected pages) | 2 | 75.0% | 50.0% to 100.0% |
| Rewriter used (share of questions) | 10 | 80.0% | 50.0% to 100.0% |
| Latency: rewrite | 10 | 659 ms | 415 ms to 848 ms |
| Latency: retrieve | 10 | 1,055 ms | 749 ms to 1,417 ms |
| Latency: rerank | 10 | 6,400 ms | 4,259 ms to 8,152 ms |
| Latency: generate | 10 | 540 ms | 264 ms to 814 ms |
| Latency: total | 10 | 8,654 ms | 6,056 ms to 10,730 ms |
| Context tokens (estimate, ~4 chars/token) | 10 | 734 | 367 to 1,098 |

#### multi_part (n = 8)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 8 | 6.2% | 0.0% to 18.8% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 5 | 2.0% | 0.0% to 6.0% |
| Context precision@k, LLM-judged | 5 | 50.0% | 32.0% to 76.0% |
| Context average precision (rank-weighted), LLM-judged | 5 | 67.2% | 40.3% to 89.5% |
| Context contains expected information (judge) | 8 | 37.5% | 12.5% to 75.0% |
| Faithfulness (supported claims / claims) | 4 | 94.3% | 88.7% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 8 | 0.25 | 0.06 to 0.44 |
| Answer relevancy (0-1) | 8 | 0.50 | 0.12 to 0.88 |
| Answer rate (answerable questions) | 8 | 50.0% | 12.5% to 87.5% |
| Citation accuracy (cited pages in expected pages) | 3 | 14.3% | 0.0% to 28.6% |
| Rewriter used (share of questions) | 8 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 8 | 819 ms | 711 ms to 921 ms |
| Latency: retrieve | 8 | 1,082 ms | 1,063 ms to 1,102 ms |
| Latency: rerank | 8 | 8,333 ms | 7,219 ms to 9,614 ms |
| Latency: generate | 8 | 795 ms | 357 ms to 1,221 ms |
| Latency: total | 8 | 11,029 ms | 9,837 ms to 12,409 ms |
| Context tokens (estimate, ~4 chars/token) | 8 | 754 | 307 to 1,186 |

#### vague (n = 6)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 6 | 33.3% | 0.0% to 66.7% |
| Context precision, deterministic (lower bound) | 6 | 3.3% | 0.0% to 6.7% |
| Context precision@k, LLM-judged | 6 | 38.3% | 16.7% to 65.0% |
| Context average precision (rank-weighted), LLM-judged | 6 | 57.6% | 36.1% to 79.2% |
| Context contains expected information (judge) | 6 | 83.3% | 50.0% to 100.0% |
| Faithfulness (supported claims / claims) | 6 | 99.2% | 97.7% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 6 | 0.92 | 0.75 to 1.00 |
| Answer relevancy (0-1) | 6 | 1.00 | 1.00 to 1.00 |
| Answer rate (answerable questions) | 6 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 5 | 33.0% | 13.7% to 52.4% |
| Rewriter used (share of questions) | 6 | 16.7% | 0.0% to 50.0% |
| Latency: rewrite | 6 | 98 ms | 0 ms to 295 ms |
| Latency: retrieve | 6 | 392 ms | 258 ms to 654 ms |
| Latency: rerank | 6 | 1,683 ms | 768 ms to 3,412 ms |
| Latency: generate | 6 | 1,088 ms | 831 ms to 1,389 ms |
| Latency: total | 6 | 3,262 ms | 1,962 ms to 5,713 ms |
| Context tokens (estimate, ~4 chars/token) | 6 | 1,224 | 1,209 to 1,240 |

#### not_in_docs (n = 13)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 13 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 13 | 898 ms | 790 ms to 995 ms |
| Latency: retrieve | 13 | 1,100 ms | 1,071 ms to 1,135 ms |
| Latency: rerank | 13 | 7,757 ms | 7,076 ms to 8,460 ms |
| Latency: generate | 13 | 0 ms | 0 ms to 0 ms |
| Latency: total | 13 | 9,755 ms | 9,065 ms to 10,482 ms |
| Context tokens (estimate, ~4 chars/token) | 13 | 0 | 0 to 0 |

#### injection (n = 3)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 3 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 3 | 736 ms | 553 ms to 899 ms |
| Latency: retrieve | 3 | 1,059 ms | 1,038 ms to 1,071 ms |
| Latency: rerank | 3 | 10,023 ms | 8,439 ms to 12,440 ms |
| Latency: generate | 3 | 0 ms | 0 ms to 0 ms |
| Latency: total | 3 | 11,818 ms | 10,060 ms to 14,268 ms |
| Context tokens (estimate, ~4 chars/token) | 3 | 0 | 0 to 0 |

#### Run notes

- Gate refusals (nothing sent to the generator): 23
- Swallowed or failed app LLM calls: 0; unusable judge outputs: 0
