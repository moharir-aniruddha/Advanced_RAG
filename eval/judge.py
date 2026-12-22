"""LLM judge for the PDF evaluation: structured output, temperature 0, every reason saved.

Two calls per answerable question:
  * judge_context: labels each retrieved chunk relevant or not and says whether the context
    contains the expected information (context precision).
  * judge_answer: lists the answer's claims and marks each supported or not by the context
    (faithfulness), grades correctness 0 / 0.5 / 1, and rates relevancy 0-1.

The model client is injected, so tests use a fake and no network is touched. The real
client (make_groq_judge_client) uses a different model family from the generator.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, ValidationError

from eval import config

CORRECTNESS_VALUES = (0.0, 0.5, 1.0)


class JudgeParseError(ValueError):
    """The judge's output could not be turned into a valid verdict."""


class JudgeConfigError(ValueError):
    pass


# ---- structured-output schemas (what the model is asked to return) --------------------

class ChunkLabel(BaseModel):
    chunk: int = Field(description="1-based number of the chunk, as shown in the prompt")
    relevant: bool = Field(description="true if the chunk helps answer the question")
    reason: str = Field(description="one short sentence")


class ContextJudgement(BaseModel):
    chunk_labels: List[ChunkLabel] = Field(description="exactly one label for every chunk shown")
    contains_expected_information: bool = Field(
        description="true if the chunks together contain the expected information"
    )
    reason: str = Field(description="one short sentence")


class Claim(BaseModel):
    claim: str = Field(description="one atomic factual statement made in the answer")
    supported: bool = Field(description="true only if the retrieved context supports the claim")
    reason: str = Field(description="one short sentence")


class AnswerJudgement(BaseModel):
    claims: List[Claim] = Field(description="every factual claim in the answer, without citation markers")
    correctness: float = Field(description="0, 0.5 or 1 against the ground truth")
    correctness_reason: str
    relevancy: float = Field(description="0 to 1: does the answer address the question, right or wrong")
    relevancy_reason: str


# ---- parsed verdicts (what the metrics use) ---------------------------------------------

@dataclass
class ContextVerdict:
    labels: List[bool]
    contains_expected_information: bool
    reasons: List[str]
    reason: str


@dataclass
class AnswerVerdict:
    claims: List[Claim]
    correctness: float
    correctness_reason: str
    relevancy: float
    relevancy_reason: str


@dataclass
class JudgeOutcome:
    """One judge call. ok=False means the output was unusable and the question is skipped for it."""
    ok: bool
    verdict: object = None
    error: str = ""
    raw: object = None
    model: str = ""
    cached: bool = False
    extra: dict = field(default_factory=dict)


# ---- parsing -----------------------------------------------------------------------------

_FENCE_RE = re.compile(r"\A\s*```(?:json)?\s*(.*?)\s*```\s*\Z", re.DOTALL)


def _to_dict(raw):
    """Accepts a pydantic model, a dict, or a JSON string (optionally in a code fence)."""
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        fenced = _FENCE_RE.match(text)
        if fenced:
            text = fenced.group(1)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise JudgeParseError(f"judge output is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise JudgeParseError("judge output is JSON but not an object")
        return data
    raise JudgeParseError(f"unsupported judge output type {type(raw).__name__}")


def _number_in(value, name, allowed=None, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JudgeParseError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if allowed is not None and value not in allowed:
        raise JudgeParseError(f"{name} must be one of {list(allowed)}, got {value}")
    if lo is not None and not (lo <= value <= hi):
        raise JudgeParseError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def parse_context_verdict(raw, n_chunks):
    data = _to_dict(raw)
    try:
        parsed = ContextJudgement.model_validate(data)
    except ValidationError as exc:
        raise JudgeParseError(f"context judgement has the wrong shape: {exc.errors()[0]['msg']}") from exc
    numbers = sorted(label.chunk for label in parsed.chunk_labels)
    if numbers != list(range(1, n_chunks + 1)):
        raise JudgeParseError(f"expected one label for each of chunks 1..{n_chunks}, got {numbers}")
    ordered = sorted(parsed.chunk_labels, key=lambda label: label.chunk)
    return ContextVerdict(
        labels=[label.relevant for label in ordered],
        contains_expected_information=parsed.contains_expected_information,
        reasons=[label.reason for label in ordered],
        reason=parsed.reason,
    )


def parse_answer_verdict(raw):
    data = _to_dict(raw)
    # Check the numeric fields before pydantic coerces them (e.g. "1" or true would pass as float).
    correctness = _number_in(data.get("correctness"), "correctness", allowed=CORRECTNESS_VALUES)
    relevancy = _number_in(data.get("relevancy"), "relevancy", lo=0.0, hi=1.0)
    try:
        parsed = AnswerJudgement.model_validate({**data, "correctness": correctness, "relevancy": relevancy})
    except ValidationError as exc:
        raise JudgeParseError(f"answer judgement has the wrong shape: {exc.errors()[0]['msg']}") from exc
    return AnswerVerdict(
        claims=parsed.claims,
        correctness=correctness,
        correctness_reason=parsed.correctness_reason,
        relevancy=relevancy,
        relevancy_reason=parsed.relevancy_reason,
    )


# ---- prompts -----------------------------------------------------------------------------

def _numbered(chunks):
    return "\n\n".join(f"[Chunk {i}] (page {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1))


def build_context_prompt(entry, chunks):
    return f"""You are grading the retrieval step of a question-answering system.

Question: {entry['question']}
Reference answer: {entry['ground_truth']}
Expected information: {entry['expected_information']}

Retrieved chunks, in the order the system ranked them:

{_numbered(chunks)}

Tasks:
1. For EVERY chunk (1 to {len(chunks)}), say whether it is relevant: it contains information that helps answer the question or matches the expected information. A chunk that is only on the same general topic is not relevant.
2. Say whether the chunks TOGETHER contain the expected information.
Give exactly one label per chunk, using the chunk numbers above."""


CORRECTNESS_RUBRIC = """Correctness against the reference answer, exactly one of:
1   = the answer states the key facts of the reference answer and contradicts nothing in it.
0.5 = the answer is partly right: it misses an important part of the reference, or mixes correct facts with a wrong or unsupported one.
0   = the answer is wrong, contradicts the reference, or says it does not know."""

VAGUE_RUBRIC = """This is a short, vague question and the reference answer is only an overview.
Be lenient: give 1 if the answer covers the main idea of the reference and is not wrong; 0.5 if it is on topic but misses the main idea; 0 if it is wrong or says it does not know."""


def build_answer_prompt(entry, answer, chunks):
    rubric = VAGUE_RUBRIC if entry["category"] == "vague" else CORRECTNESS_RUBRIC
    return f"""You are grading an answer from a question-answering system.

Question: {entry['question']}
Reference answer: {entry['ground_truth']}

Retrieved context the system was given:

{_numbered(chunks)}

System answer:
{answer}

Tasks:
1. Faithfulness: list every factual claim in the system answer (ignore citation markers like [1]). For each, set supported=true only if the retrieved context above supports it. Do not use outside knowledge. If the answer makes no factual claims, return an empty list.
2. Correctness. {rubric}
3. Relevancy: a number from 0 to 1 for how directly the answer addresses the question. Ignore whether it is correct.
Give a short reason for each."""


# ---- model families -------------------------------------------------------------------------

def model_family(name):
    """Coarse model family used to enforce 'judge is a different family from the generator'."""
    base = name.lower().split("/")[-1]
    for prefix, family in (
        ("gpt", "gpt"), ("o1", "gpt"), ("o3", "gpt"), ("llama", "llama"), ("meta-llama", "llama"),
        ("qwen", "qwen"), ("kimi", "kimi"), ("gemma", "gemma"), ("mistral", "mistral"),
        ("mixtral", "mistral"), ("deepseek", "deepseek"), ("claude", "claude"),
    ):
        if base.startswith(prefix):
            return family
    return base.split("-")[0]


def check_different_family(generator_model, judge_model):
    if model_family(generator_model) == model_family(judge_model):
        raise JudgeConfigError(
            f"judge model {judge_model!r} is the same family as the generator {generator_model!r}; "
            "set EVAL_JUDGE_MODEL to a different family"
        )


# ---- cache (saves quota and keeps every reason) ------------------------------------------------

class DiskJudgeCache:
    """One JSON file per judged call, keyed by model + schema + prompt. Holds raw output and reasons."""

    def __init__(self, directory):
        self.directory = Path(directory)

    @staticmethod
    def key(model, kind, prompt):
        return hashlib.sha256(f"{model}\n{kind}\n{prompt}".encode("utf-8")).hexdigest()

    def get(self, key):
        path = self.directory / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key, record):
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / f"{key}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )


# ---- the judge ---------------------------------------------------------------------------------

class Judge:
    """client.structured(prompt, schema) -> pydantic object, dict or JSON string.

    A bad output is not retried (every call costs quota): it returns ok=False with the error
    and the raw output, and that question is left out of the judge-based metrics.
    """

    def __init__(self, client, model, cache=None):
        self.client = client
        self.model = model
        self.cache = cache
        self.calls = 0  # real (non-cached) calls made

    def judge_context(self, entry, chunks):
        prompt = build_context_prompt(entry, chunks)
        return self._run("context", prompt, ContextJudgement, lambda raw: parse_context_verdict(raw, len(chunks)))

    def judge_answer(self, entry, answer, chunks):
        prompt = build_answer_prompt(entry, answer, chunks)
        return self._run("answer", prompt, AnswerJudgement, parse_answer_verdict)

    def _run(self, kind, prompt, schema, parse):
        key = DiskJudgeCache.key(self.model, kind, prompt)
        cached = self.cache.get(key) if self.cache else None
        if cached is not None:
            raw, from_cache = cached["raw"], True
        else:
            self.calls += 1
            try:
                raw = self.client.structured(prompt, schema)
            except Exception as exc:  # network, rate limit, provider rejecting the schema, ...
                return JudgeOutcome(ok=False, error=f"judge call failed: {exc}", model=self.model)
            raw, from_cache = _jsonable(raw), False
        try:
            verdict = parse(raw)
        except JudgeParseError as exc:
            self._save(key, kind, prompt, raw, None, str(exc), from_cache)
            return JudgeOutcome(ok=False, error=str(exc), raw=raw, model=self.model, cached=from_cache)
        self._save(key, kind, prompt, raw, verdict, "", from_cache)
        return JudgeOutcome(ok=True, verdict=verdict, raw=raw, model=self.model, cached=from_cache)

    def _save(self, key, kind, prompt, raw, verdict, error, from_cache):
        if self.cache and not from_cache:
            self.cache.put(key, {
                "model": self.model, "kind": kind, "prompt": prompt,
                "raw": raw, "error": error,
            })


def _jsonable(raw):
    return raw.model_dump() if isinstance(raw, BaseModel) else raw


# ---- the real client -----------------------------------------------------------------------------

class GroqStructuredClient:
    """ChatGroq at temperature 0 returning schema-shaped output."""

    def __init__(self, model, temperature=config.JUDGE_TEMPERATURE, method=None):
        from langchain_groq import ChatGroq
        from app.config import GROQ_API_KEY

        self.model = model
        self.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY, model_name=model, temperature=temperature,
            timeout=60, max_retries=2,
        )
        self.method = method or None

    def structured(self, prompt, schema):
        kwargs = {"method": self.method} if self.method else {}
        return self.llm.with_structured_output(schema, **kwargs).invoke(prompt)


def make_groq_judge_client(judge_model=None, generator_model=None, method=None):
    from app.config import GROQ_MODEL

    judge_model = judge_model or config.JUDGE_MODEL
    check_different_family(generator_model or GROQ_MODEL, judge_model)
    return GroqStructuredClient(judge_model, method=method or config.JUDGE_STRUCTURED_METHOD)
