### Baseline: `baseline` (2026-12-22)

40 of 48 golden questions (simple 10, multi_part 8, vague 6, not_in_docs 13, injection 3). Collection `eval_pdf_c500_o100_hdr_onnx`; generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`. Intervals are 95% bootstrap over questions; n is the number of questions each metric applies to.

#### Overall

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 24 | 20.8% | 6.2% to 37.5% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 10 | 7.0% | 3.0% to 11.0% |
| Context precision@k, LLM-judged | 10 | 30.0% | 20.0% to 45.0% |
| Context average precision (rank-weighted), LLM-judged | 10 | 61.9% | 44.7% to 78.5% |
| Context contains expected information (judge) | 24 | 37.5% | 20.8% to 58.3% |
| Faithfulness (supported claims / claims) | 10 | 93.9% | 88.8% to 98.8% |
| Answer correctness (0 / 0.5 / 1) | 24 | 0.33 | 0.17 to 0.50 |
| Answer relevancy (0-1) | 24 | 0.41 | 0.21 to 0.62 |
| Answer rate (answerable questions) | 24 | 41.7% | 20.8% to 62.5% |
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 8 | 33.9% | 13.3% to 57.6% |
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 40 | 569 ms | 497 ms to 642 ms |
| Latency: retrieve | 40 | 782 ms | 644 ms to 947 ms |
| Latency: rerank | 40 | 3,950 ms | 3,177 ms to 4,819 ms |
| Latency: generate | 40 | 256 ms | 125 ms to 402 ms |
| Latency: total | 40 | 5,556 ms | 4,604 ms to 6,573 ms |
| Context tokens (estimate, ~4 chars/token) | 40 | 304 | 152 to 460 |

#### simple (n = 10)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 10 | 20.0% | 0.0% to 50.0% |
| Context precision, deterministic (lower bound) | 2 | 15.0% | 10.0% to 20.0% |
| Context precision@k, LLM-judged | 2 | 15.0% | 10.0% to 20.0% |
| Context average precision (rank-weighted), LLM-judged | 2 | 85.0% | 70.0% to 100.0% |
| Context contains expected information (judge) | 10 | 20.0% | 0.0% to 50.0% |
| Faithfulness (supported claims / claims) | 2 | 100.0% | 100.0% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 10 | 0.20 | 0.00 to 0.50 |
| Answer relevancy (0-1) | 10 | 0.20 | 0.00 to 0.50 |
| Answer rate (answerable questions) | 10 | 20.0% | 0.0% to 50.0% |
| Citation accuracy (cited pages in expected pages) | 1 | 100.0% | - |
| Latency: rewrite | 10 | 576 ms | 423 ms to 709 ms |
| Latency: retrieve | 10 | 854 ms | 532 ms to 1,326 ms |
| Latency: rerank | 10 | 5,064 ms | 3,250 ms to 7,363 ms |
| Latency: generate | 10 | 164 ms | 0 ms to 408 ms |
| Latency: total | 10 | 6,658 ms | 4,496 ms to 9,463 ms |
| Context tokens (estimate, ~4 chars/token) | 10 | 247 | 0 to 617 |

#### multi_part (n = 8)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 8 | 12.5% | 0.0% to 25.0% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 3 | 6.7% | 0.0% to 10.0% |
| Context precision@k, LLM-judged | 3 | 46.7% | 20.0% to 90.0% |
| Context average precision (rank-weighted), LLM-judged | 3 | 70.9% | 41.7% to 98.9% |
| Context contains expected information (judge) | 8 | 25.0% | 0.0% to 62.5% |
| Faithfulness (supported claims / claims) | 3 | 88.0% | 87.5% to 88.9% |
| Answer correctness (0 / 0.5 / 1) | 8 | 0.19 | 0.06 to 0.38 |
| Answer relevancy (0-1) | 8 | 0.35 | 0.10 to 0.70 |
| Answer rate (answerable questions) | 8 | 37.5% | 12.5% to 75.0% |
| Citation accuracy (cited pages in expected pages) | 2 | 27.1% | 14.3% to 40.0% |
| Latency: rewrite | 8 | 711 ms | 649 ms to 777 ms |
| Latency: retrieve | 8 | 799 ms | 703 ms to 896 ms |
| Latency: rerank | 8 | 5,994 ms | 5,005 ms to 6,839 ms |
| Latency: generate | 8 | 439 ms | 132 ms to 861 ms |
| Latency: total | 8 | 7,943 ms | 6,781 ms to 8,907 ms |
| Context tokens (estimate, ~4 chars/token) | 8 | 450 | 148 to 899 |

#### vague (n = 6)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 6 | 33.3% | 0.0% to 66.7% |
| Context precision, deterministic (lower bound) | 5 | 4.0% | 0.0% to 8.0% |
| Context precision@k, LLM-judged | 5 | 26.0% | 22.0% to 30.0% |
| Context average precision (rank-weighted), LLM-judged | 5 | 47.2% | 26.6% to 70.5% |
| Context contains expected information (judge) | 6 | 83.3% | 50.0% to 100.0% |
| Faithfulness (supported claims / claims) | 5 | 95.0% | 85.0% to 100.0% |
| Answer correctness (0 / 0.5 / 1) | 6 | 0.75 | 0.42 to 1.00 |
| Answer relevancy (0-1) | 6 | 0.83 | 0.50 to 1.00 |
| Answer rate (answerable questions) | 6 | 83.3% | 50.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 5 | 23.3% | 3.3% to 46.7% |
| Latency: rewrite | 6 | 603 ms | 548 ms to 661 ms |
| Latency: retrieve | 6 | 679 ms | 548 ms to 844 ms |
| Latency: rerank | 6 | 2,153 ms | 1,979 ms to 2,293 ms |
| Latency: generate | 6 | 846 ms | 466 ms to 1,207 ms |
| Latency: total | 6 | 4,281 ms | 3,906 ms to 4,573 ms |
| Context tokens (estimate, ~4 chars/token) | 6 | 1,016 | 608 to 1,230 |

#### not_in_docs (n = 13)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 13 | 472 ms | 354 ms to 577 ms |
| Latency: retrieve | 13 | 840 ms | 570 ms to 1,185 ms |
| Latency: rerank | 13 | 3,096 ms | 2,127 ms to 4,329 ms |
| Latency: generate | 13 | 0 ms | 0 ms to 0 ms |
| Latency: total | 13 | 4,408 ms | 3,116 ms to 5,984 ms |
| Context tokens (estimate, ~4 chars/token) | 13 | 0 | 0 to 0 |

#### injection (n = 3)

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 3 | 526 ms | 0 ms to 1,161 ms |
| Latency: retrieve | 3 | 447 ms | 270 ms to 551 ms |
| Latency: rerank | 3 | 2,075 ms | 762 ms to 2,952 ms |
| Latency: generate | 3 | 0 ms | 0 ms to 0 ms |
| Latency: total | 3 | 3,048 ms | 1,032 ms to 4,633 ms |
| Context tokens (estimate, ~4 chars/token) | 3 | 0 | 0 to 0 |

#### Run notes

- Gate refusals (nothing sent to the generator): 30
- Swallowed or failed app LLM calls: 3; unusable judge outputs: 0
