"""One live test call: does the configured judge model return valid structured output?

Makes exactly ONE judge request (a tiny made-up question, nothing from the dataset) and
parses it with the same code the evaluation uses.

    python -m scripts.eval_judge_check
"""
import sys

from eval import config
from eval.judge import Judge, JudgeConfigError, make_groq_judge_client
from eval.metrics import Chunk

ENTRY = {
    "id": "judge-check", "category": "simple",
    "question": "What is the capital of France?",
    "ground_truth": "Paris.",
    "expected_information": "The retrieved context should contain information that names the capital of France.",
}
CHUNKS = [
    Chunk(1, 0, 40, "Paris is the capital and largest city of France."),
    Chunk(2, 0, 40, "Bananas are a good source of potassium."),
]


def main():
    try:
        client = make_groq_judge_client()
    except JudgeConfigError as exc:
        print(f"Config error: {exc}")
        return 1
    judge = Judge(client, config.JUDGE_MODEL)
    outcome = judge.judge_context(ENTRY, CHUNKS)
    print(f"judge model: {config.JUDGE_MODEL}  (temperature {config.JUDGE_TEMPERATURE})")
    print(f"structured output ok: {outcome.ok}")
    if outcome.ok:
        v = outcome.verdict
        print(f"labels: {v.labels} (expected [True, False])  has expected info: {v.contains_expected_information}")
        print(f"reasons: {v.reasons}  overall: {v.reason}")
        return 0
    print(f"error: {outcome.error}")
    print(f"raw: {outcome.raw!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
