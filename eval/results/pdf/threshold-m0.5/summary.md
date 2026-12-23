### Baseline: `threshold-m0.5` (2026-12-23)

40 of 48 golden questions (simple 10, multi_part 8, vague 6, not_in_docs 13, injection 3). Collection `eval_pdf_c500_o100_hdr_onnx`; generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`. Intervals are 95% bootstrap over questions; n is the number of questions each metric applies to.

#### Overall

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 24 | 54.2% | 35.4% to 70.8% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 24 | 8.8% | 5.8% to 11.7% |
| Context precision@k, LLM-judged | 24 | 33.8% | 25.0% to 44.6% |
| Context average precision (rank-weighted), LLM-judged | 24 | 68.3% | 56.2% to 80.4% |
| Context contains expected information (judge) | 24 | 79.2% | 62.5% to 91.7% |
| Faithfulness (supported claims / claims) | 22 | 96.7% | 93.5% to 99.4% |
| Answer correctness (0 / 0.5 / 1) | 24 | 0.73 | 0.58 to 0.85 |
| Answer relevancy (0-1) | 24 | 0.91 | 0.79 to 1.00 |
| Answer rate (answerable questions) | 24 | 91.7% | 79.2% to 100.0% |
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 15 | 45.0% | 30.0% to 59.9% |
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 40 | 82.5% | 70.0% to 95.0% |
| Latency: rewrite | 40 | 690 ms | 580 ms to 797 ms |
| Latency: retrieve | 40 | 1,175 ms | 1,014 ms to 1,343 ms |
| Latency: rerank | 40 | 12,056 ms | 10,246 ms to 14,006 ms |
| Latency: generate | 40 | 669 ms | 472 ms to 850 ms |
| Latency: total | 40 | 14,590 ms | 12,583 ms to 16,688 ms |
| Context tokens (estimate, ~4 chars/token) | 40 | 729 | 542 to 909 |

#### simple (n = 10)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 10 | 90.0% | 75.0% to 100.0% |
| Context precision, deterministic (lower bound) | 10 | 15.0% | 12.0% to 18.0% |
| Context precision@k, LLM-judged | 10 | 24.0% | 15.0% to 34.0% |
| Context average precision (rank-weighted), LLM-judged | 10 | 83.2% | 64.3% to 99.5% |
| Context contains expected information (judge) | 10 | 100.0% | 100.0% to 100.0% |
| Faithfulness (supported claims / claims) | 9 | 97.2% | 91.7% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 10 | 0.80 | 0.60 to 1.00 |
| Answer relevancy (0-1) | 10 | 0.91 | 0.73 to 1.00 |
| Answer rate (answerable questions) | 10 | 90.0% | 70.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 4 | 79.2% | 58.3% to 100.0% |
| Rewriter used (share of questions) | 10 | 80.0% | 50.0% to 100.0% |
| Latency: rewrite | 10 | 659 ms | 415 ms to 848 ms |
| Latency: retrieve | 10 | 1,348 ms | 969 ms to 1,895 ms |
| Latency: rerank | 10 | 11,091 ms | 7,542 ms to 14,073 ms |
| Latency: generate | 10 | 945 ms | 815 ms to 1,066 ms |
| Latency: total | 10 | 14,044 ms | 10,000 ms to 17,619 ms |
| Context tokens (estimate, ~4 chars/token) | 10 | 1,227 | 1,213 to 1,239 |

#### multi_part (n = 8)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 8 | 25.0% | 6.2% to 43.8% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 8 | 5.0% | 1.2% to 8.8% |
| Context precision@k, LLM-judged | 8 | 42.5% | 30.0% to 60.0% |
| Context average precision (rank-weighted), LLM-judged | 8 | 57.7% | 40.9% to 75.4% |
| Context contains expected information (judge) | 8 | 50.0% | 12.5% to 87.5% |
| Faithfulness (supported claims / claims) | 7 | 93.9% | 88.2% to 98.8% |
| Answer correctness (0 / 0.5 / 1) | 8 | 0.50 | 0.31 to 0.69 |
| Answer relevancy (0-1) | 8 | 0.85 | 0.60 to 1.00 |
| Answer rate (answerable questions) | 8 | 87.5% | 62.5% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 6 | 32.1% | 15.5% to 46.4% |
| Rewriter used (share of questions) | 8 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 8 | 819 ms | 711 ms to 921 ms |
| Latency: retrieve | 8 | 1,177 ms | 1,142 ms to 1,239 ms |
| Latency: rerank | 8 | 13,827 ms | 12,394 ms to 15,517 ms |
| Latency: generate | 8 | 1,347 ms | 1,219 ms to 1,475 ms |
| Latency: total | 8 | 17,170 ms | 15,889 ms to 18,696 ms |
| Context tokens (estimate, ~4 chars/token) | 8 | 1,193 | 1,162 to 1,225 |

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
| Latency: retrieve | 6 | 428 ms | 277 ms to 726 ms |
| Latency: rerank | 6 | 3,069 ms | 1,146 ms to 6,572 ms |
| Latency: generate | 6 | 1,088 ms | 831 ms to 1,389 ms |
| Latency: total | 6 | 4,684 ms | 2,423 ms to 8,929 ms |
| Context tokens (estimate, ~4 chars/token) | 6 | 1,224 | 1,209 to 1,240 |

#### not_in_docs (n = 13)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 13 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 13 | 898 ms | 790 ms to 995 ms |
| Latency: retrieve | 13 | 1,276 ms | 1,137 ms to 1,435 ms |
| Latency: rerank | 13 | 14,837 ms | 12,181 ms to 17,960 ms |
| Latency: generate | 13 | 0 ms | 0 ms to 0 ms |
| Latency: total | 13 | 17,011 ms | 14,301 ms to 20,249 ms |
| Context tokens (estimate, ~4 chars/token) | 13 | 0 | 0 to 0 |

#### injection (n = 3)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 3 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 3 | 736 ms | 553 ms to 899 ms |
| Latency: retrieve | 3 | 1,648 ms | 1,369 ms to 1,980 ms |
| Latency: rerank | 3 | 16,469 ms | 14,764 ms to 19,495 ms |
| Latency: generate | 3 | 0 ms | 0 ms to 0 ms |
| Latency: total | 3 | 18,853 ms | 17,297 ms to 21,621 ms |
| Context tokens (estimate, ~4 chars/token) | 3 | 0 | 0 to 0 |

#### Run notes

- Gate refusals (nothing sent to the generator): 16
- Swallowed or failed app LLM calls: 0; unusable judge outputs: 0
