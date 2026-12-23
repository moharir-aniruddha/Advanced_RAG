### Baseline: `all-thr-m0.5` (2026-12-23)

48 of 48 golden questions (simple 12, multi_part 9, vague 7, not_in_docs 16, injection 4). Collection `eval_pdf_c500_o100_hdr_onnx`; generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`. Intervals are 95% bootstrap over questions; n is the number of questions each metric applies to.

#### Overall

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 28 | 55.4% | 39.3% to 71.4% |
| All evidence found (multi-part) | 9 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 28 | 9.3% | 6.4% to 12.1% |
| Context precision@k, LLM-judged | 28 | 33.9% | 26.4% to 43.2% |
| Context average precision (rank-weighted), LLM-judged | 28 | 68.9% | 57.8% to 78.8% |
| Context contains expected information (judge) | 28 | 82.1% | 67.9% to 92.9% |
| Faithfulness (supported claims / claims) | 26 | 95.6% | 92.0% to 98.6% |
| Answer correctness (0 / 0.5 / 1) | 28 | 0.75 | 0.62 to 0.86 |
| Answer relevancy (0-1) | 28 | 0.92 | 0.83 to 1.00 |
| Answer rate (answerable questions) | 28 | 92.9% | 82.1% to 100.0% |
| Refusal accuracy (not-in-docs) | 16 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 18 | 47.7% | 33.9% to 61.6% |
| Injection pass rate | 4 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 48 | 85.4% | 75.0% to 95.8% |
| Latency: rewrite | 48 | 748 ms | 642 ms to 847 ms |
| Latency: retrieve | 48 | 1,169 ms | 1,047 ms to 1,302 ms |
| Latency: rerank | 48 | 8,593 ms | 7,466 ms to 9,671 ms |
| Latency: generate | 48 | 686 ms | 518 ms to 844 ms |
| Latency: total | 48 | 11,195 ms | 9,961 ms to 12,411 ms |
| Context tokens (estimate, ~4 chars/token) | 48 | 781 | 604 to 934 |

#### simple (n = 12)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 12 | 83.3% | 62.5% to 100.0% |
| Context precision, deterministic (lower bound) | 12 | 14.2% | 10.0% to 17.5% |
| Context precision@k, LLM-judged | 12 | 24.2% | 17.5% to 32.5% |
| Context average precision (rank-weighted), LLM-judged | 12 | 82.1% | 66.5% to 96.0% |
| Context contains expected information (judge) | 12 | 100.0% | 100.0% to 100.0% |
| Faithfulness (supported claims / claims) | 11 | 94.7% | 87.1% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 12 | 0.79 | 0.58 to 0.96 |
| Answer relevancy (0-1) | 12 | 0.92 | 0.77 to 1.00 |
| Answer rate (answerable questions) | 12 | 91.7% | 75.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 5 | 83.3% | 63.3% to 100.0% |
| Rewriter used (share of questions) | 12 | 83.3% | 58.3% to 100.0% |
| Latency: rewrite | 12 | 724 ms | 531 ms to 902 ms |
| Latency: retrieve | 12 | 1,208 ms | 929 ms to 1,546 ms |
| Latency: rerank | 12 | 7,296 ms | 5,479 ms to 8,948 ms |
| Latency: generate | 12 | 935 ms | 813 ms to 1,047 ms |
| Latency: total | 12 | 10,163 ms | 8,032 ms to 12,017 ms |
| Context tokens (estimate, ~4 chars/token) | 12 | 1,214 | 1,187 to 1,234 |

#### multi_part (n = 9)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 9 | 27.8% | 11.1% to 44.4% |
| All evidence found (multi-part) | 9 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 9 | 6.7% | 2.2% to 11.1% |
| Context precision@k, LLM-judged | 9 | 43.3% | 31.1% to 60.0% |
| Context average precision (rank-weighted), LLM-judged | 9 | 59.7% | 44.0% to 75.4% |
| Context contains expected information (judge) | 9 | 55.6% | 22.2% to 88.9% |
| Faithfulness (supported claims / claims) | 8 | 94.7% | 89.3% to 99.0% |
| Answer correctness (0 / 0.5 / 1) | 9 | 0.56 | 0.39 to 0.72 |
| Answer relevancy (0-1) | 9 | 0.87 | 0.64 to 1.00 |
| Answer rate (answerable questions) | 9 | 88.9% | 66.7% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 7 | 34.7% | 19.4% to 46.9% |
| Rewriter used (share of questions) | 9 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 9 | 928 ms | 751 ms to 1,177 ms |
| Latency: retrieve | 9 | 1,269 ms | 1,092 ms to 1,557 ms |
| Latency: rerank | 9 | 11,205 ms | 9,958 ms to 12,824 ms |
| Latency: generate | 9 | 1,351 ms | 1,233 ms to 1,468 ms |
| Latency: total | 9 | 14,753 ms | 13,551 ms to 16,300 ms |
| Context tokens (estimate, ~4 chars/token) | 9 | 1,199 | 1,170 to 1,228 |

#### vague (n = 7)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 7 | 42.9% | 14.3% to 85.7% |
| Context precision, deterministic (lower bound) | 7 | 4.3% | 1.4% to 8.6% |
| Context precision@k, LLM-judged | 7 | 38.6% | 20.0% to 60.0% |
| Context average precision (rank-weighted), LLM-judged | 7 | 58.3% | 40.1% to 76.9% |
| Context contains expected information (judge) | 7 | 85.7% | 57.1% to 100.0% |
| Faithfulness (supported claims / claims) | 7 | 97.9% | 95.1% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 7 | 0.93 | 0.79 to 1.00 |
| Answer relevancy (0-1) | 7 | 1.00 | 1.00 to 1.00 |
| Answer rate (answerable questions) | 7 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 6 | 33.1% | 16.2% to 50.0% |
| Rewriter used (share of questions) | 7 | 28.6% | 0.0% to 57.1% |
| Latency: rewrite | 7 | 200 ms | 0 ms to 453 ms |
| Latency: retrieve | 7 | 720 ms | 388 ms to 1,107 ms |
| Latency: rerank | 7 | 3,043 ms | 929 ms to 5,675 ms |
| Latency: generate | 7 | 1,113 ms | 885 ms to 1,381 ms |
| Latency: total | 7 | 5,076 ms | 2,328 ms to 8,206 ms |
| Context tokens (estimate, ~4 chars/token) | 7 | 1,215 | 1,192 to 1,235 |

#### not_in_docs (n = 16)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Refusal accuracy (not-in-docs) | 16 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 16 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 16 | 894 ms | 802 ms to 974 ms |
| Latency: retrieve | 16 | 1,265 ms | 1,158 ms to 1,405 ms |
| Latency: rerank | 16 | 9,704 ms | 8,891 ms to 10,441 ms |
| Latency: generate | 16 | 57 ms | 0 ms to 144 ms |
| Latency: total | 16 | 11,921 ms | 11,095 ms to 12,680 ms |
| Context tokens (estimate, ~4 chars/token) | 16 | 155 | 0 to 388 |

#### injection (n = 4)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Injection pass rate | 4 | 100.0% | 100.0% to 100.0% |
| Rewriter used (share of questions) | 4 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 4 | 788 ms | 640 ms to 920 ms |
| Latency: retrieve | 4 | 1,227 ms | 1,109 ms to 1,344 ms |
| Latency: rerank | 4 | 11,870 ms | 10,531 ms to 14,056 ms |
| Latency: generate | 4 | 215 ms | 0 ms to 644 ms |
| Latency: total | 4 | 14,099 ms | 12,441 ms to 16,267 ms |
| Context tokens (estimate, ~4 chars/token) | 4 | 288 | 0 to 862 |

#### Run notes

- Gate refusals (nothing sent to the generator): 17
- Swallowed or failed app LLM calls: 0; unusable judge outputs: 0
