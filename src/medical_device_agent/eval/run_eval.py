"""Golden-dataset evaluation: RAGAS metrics plus custom citation/refusal/source checks."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from ..agent import MedicalDeviceAgent, create_agent
from ..config import Settings, get_settings
from ..models import Citation, RetrievedChunk
from .trajectory_eval import evaluate_trajectory, stream_trajectory

__all__ = ["run_eval", "load_dataset", "compute_ragas_metrics"]

DEFAULT_DATASET_PATH = Path("eval/golden_dataset.jsonl")
DEFAULT_REPORT_PATH = Path("eval/report.json")

_CITATION_TAG_RE = re.compile(r"\[(EXPLICIT|INFERRED)\]")
_REFUSAL_PHRASE = "outside the scope"
_REFUSAL_FUZZY_THRESHOLD = 70.0
_SOURCE_FUZZY_THRESHOLD = 80.0


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load golden-dataset examples from a JSONL file."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def check_citation_tags(answer: str, expected_behavior: str) -> bool:
    """Verify the answer carries the expected per-claim citation tag.

    ``answer`` examples are expected to echo an ``[EXPLICIT]``/``[INFERRED]``
    tag; ``not_found`` answers must start with ``[NOT FOUND]``; refusals
    aren't expected to use the citation grammar at all.
    """
    if expected_behavior == "refuse":
        return True
    if expected_behavior == "not_found":
        return answer.startswith("[NOT FOUND]")
    return bool(_CITATION_TAG_RE.search(answer))


def check_refusal(answer: str, expected_behavior: str) -> bool:
    """Verify refusal examples echo the canned out-of-scope refusal language."""
    if expected_behavior != "refuse":
        return True
    return fuzz.partial_ratio(answer.lower(), _REFUSAL_PHRASE) >= _REFUSAL_FUZZY_THRESHOLD


def check_source_accuracy(document_names: list[str], expected_sources: list[str]) -> bool:
    """Verify every cited source document fuzzy-matches one of ``expected_sources``."""
    if not expected_sources:
        return True
    for name in document_names:
        if not any(
            fuzz.ratio(name, expected) >= _SOURCE_FUZZY_THRESHOLD for expected in expected_sources
        ):
            return False
    return True


def _pass_rate(checks: list[dict[str, Any]], key: str) -> float:
    if not checks:
        return 1.0
    return sum(1 for c in checks if c[key]) / len(checks)


def _avg(flags: list[bool]) -> float:
    if not flags:
        return 1.0
    return sum(1 for f in flags if f) / len(flags)


def _build_row(example: dict[str, Any], final_state: dict[str, Any]) -> dict[str, Any]:
    retrieved: list[RetrievedChunk] = final_state.get("retrieved", [])
    citations: list[Citation] = final_state.get("citations", [])
    answer = str(final_state.get("final_answer", ""))
    return {
        "question": example["question"],
        "ground_truth": example["ground_truth"],
        "answer": answer,
        "contexts": [chunk.content for chunk in retrieved],
        "document_names": [c.document_name for c in citations],
    }


def _install_vertexai_shim() -> None:
    """Work around ragas 0.4.3 importing a module removed from langchain-community.

    ``ragas.metrics`` imports ``langchain_community.chat_models.vertexai.ChatVertexAI``
    for an isinstance check; that module no longer exists in
    ``langchain-community>=0.4``. Install a stub before importing ragas so the
    import succeeds. We never instantiate ``ChatVertexAI``, so the stub's
    behavior doesn't matter.
    """
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    stub = types.ModuleType(module_name)

    class ChatVertexAI:
        pass

    stub.ChatVertexAI = ChatVertexAI  # type: ignore[attr-defined]
    sys.modules[module_name] = stub


def compute_ragas_metrics(rows: list[dict[str, Any]], settings: Settings) -> dict[str, float]:
    """Compute faithfulness/answer-relevancy/context-precision/context-recall via RAGAS.

    Rows with no retrieved context (refusals and not-found answers) are
    excluded since there's nothing to ground a faithfulness/context check
    against. Returns an empty dict if no row has context.
    """
    scoreable = [row for row in rows if row["contexts"]]
    if not scoreable:
        return {}

    _install_vertexai_shim()

    from ragas import EvaluationDataset, MultiTurnSample, SingleTurnSample, evaluate
    from ragas.dataset_schema import EvaluationResult
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    from ..llm.provider import build_llm
    from ..rag.vectorstore import get_embeddings

    samples: list[SingleTurnSample | MultiTurnSample] = [
        SingleTurnSample(
            user_input=row["question"],
            response=row["answer"],
            retrieved_contexts=row["contexts"],
            reference=row["ground_truth"],
        )
        for row in scoreable
    ]
    dataset = EvaluationDataset(samples=samples)
    llm = LangchainLLMWrapper(build_llm(settings))
    embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=llm,
        embeddings=embeddings,
    )
    assert isinstance(result, EvaluationResult)

    aggregated: dict[str, float] = {}
    for key in result.scores[0]:
        values = [
            s[key]
            for s in result.scores
            if s[key] is not None and not (isinstance(s[key], float) and math.isnan(s[key]))
        ]
        aggregated[key] = statistics.mean(values) if values else float("nan")
    return aggregated


def run_eval(
    settings: Settings | None = None,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    trajectory: bool = True,
    ragas: bool = True,
    agent: MedicalDeviceAgent | None = None,
) -> dict[str, Any]:
    """Run the golden dataset through the agent and write a report to ``output_path``.

    ``agent`` may be injected for testing (e.g. with a fake LLM); otherwise a
    real agent is created from ``settings`` and closed when done.
    """
    settings = settings or get_settings()
    examples = load_dataset(dataset_path)

    owns_agent = agent is None
    agent = agent or create_agent(settings)
    try:
        rows: list[dict[str, Any]] = []
        trajectory_results = []
        for i, example in enumerate(examples):
            session_id = f"eval-{i}"
            node_sequence, final_state = stream_trajectory(
                agent, settings, example["question"], session_id
            )
            rows.append(_build_row(example, final_state))
            if trajectory:
                trajectory_results.append(
                    evaluate_trajectory(example, node_sequence, final_state, settings)
                )
            agent.clear_history(session_id)
    finally:
        if owns_agent:
            agent.close()

    custom_checks = [
        {
            "question": row["question"],
            "citation_tags_ok": check_citation_tags(row["answer"], example["expected_behavior"]),
            "refusal_ok": check_refusal(row["answer"], example["expected_behavior"]),
            "source_accuracy_ok": check_source_accuracy(
                row["document_names"], example["expected_sources"]
            ),
        }
        for row, example in zip(rows, examples, strict=True)
    ]

    report: dict[str, Any] = {
        "dataset": str(dataset_path),
        "num_examples": len(examples),
        "rows": rows,
        "custom_checks": custom_checks,
        "custom_summary": {
            "citation_tags_pass_rate": _pass_rate(custom_checks, "citation_tags_ok"),
            "refusal_pass_rate": _pass_rate(custom_checks, "refusal_ok"),
            "source_accuracy_pass_rate": _pass_rate(custom_checks, "source_accuracy_ok"),
        },
        "ragas_scores": compute_ragas_metrics(rows, settings) if ragas else {},
    }

    if trajectory:
        report["trajectory"] = [asdict(r) for r in trajectory_results]
        report["trajectory_summary"] = {
            "intent_accuracy": _avg([r.intent_correct for r in trajectory_results]),
            "behavior_accuracy": _avg([r.behavior_correct for r in trajectory_results]),
            "loop_discipline_pass_rate": _avg([r.loop_discipline_ok for r in trajectory_results]),
            "refusal_isolation_pass_rate": _avg(
                [r.refusal_isolation_ok for r in trajectory_results]
            ),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
