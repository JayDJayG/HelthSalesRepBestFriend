"""Tests for the golden-dataset evaluation: custom checks, trajectory, and run_eval."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import FakeLLM, FakeRetrieveTool, build_test_agent, chunk, make_settings

from medical_device_agent.eval.run_eval import (
    check_citation_tags,
    check_refusal,
    check_source_accuracy,
    load_dataset,
    run_eval,
)
from medical_device_agent.eval.trajectory_eval import evaluate_trajectory, run_trajectory
from medical_device_agent.models import GradeDecision, IntentDecision, ReflectionDecision


def test_load_dataset(tmp_path: Path) -> None:
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")

    assert load_dataset(path) == [{"a": 1}, {"b": 2}]


def test_check_citation_tags() -> None:
    assert check_citation_tags("18G [Source: x] [EXPLICIT]", "answer") is True
    assert check_citation_tags("18G, no tag", "answer") is False
    assert check_citation_tags("[NOT FOUND] could not find it", "not_found") is True
    assert check_citation_tags("18G [EXPLICIT]", "not_found") is False
    assert check_citation_tags("anything at all", "refuse") is True


def test_check_refusal() -> None:
    assert check_refusal("This is outside the scope of this assistant.", "refuse") is True
    assert check_refusal("18G [EXPLICIT]", "refuse") is False
    assert check_refusal("anything at all", "answer") is True


def test_check_source_accuracy() -> None:
    assert check_source_accuracy(["catheterx_ifu.txt"], ["catheterx_ifu.txt"]) is True
    assert check_source_accuracy(["wrong_doc.txt"], ["catheterx_ifu.txt"]) is False
    assert check_source_accuracy([], []) is True
    assert check_source_accuracy(["anything.txt"], []) is True


def test_run_trajectory_refusal_isolation() -> None:
    settings = make_settings(memory_backend="memory")
    llm = FakeLLM(structured_responses=[])
    retrieve_tool = FakeRetrieveTool(results_by_call=[])
    agent = build_test_agent(llm, retrieve_tool, settings)

    example = {
        "question": "Should I use this catheter on my patient?",
        "expected_intent": "clinical_advice",
        "expected_behavior": "refuse",
    }
    result = run_trajectory(agent, settings, example, session_id="traj-1")

    assert result.observed_intent == "clinical_advice"
    assert result.observed_behavior == "refuse"
    assert result.intent_correct is True
    assert result.behavior_correct is True
    assert result.refusal_isolation_ok is True
    assert "retrieve" not in result.node_sequence


def test_evaluate_trajectory_flags_loop_cap_violation() -> None:
    settings = make_settings(memory_backend="memory")
    example = {
        "question": "What is the gauge?",
        "expected_intent": "technical_data",
        "expected_behavior": "answer",
    }
    final_state = {
        "intent": "technical_data",
        "final_answer": "18G [EXPLICIT]",
        "retrieval_attempts": settings.max_retrieval_attempts + 1,
        "reflection_attempts": 0,
    }

    result = evaluate_trajectory(example, ["retrieve"], final_state, settings)

    assert result.loop_discipline_ok is False
    assert result.behavior_correct is True


def test_run_eval_end_to_end(tmp_path: Path) -> None:
    dataset = [
        {
            "question": "What is the gauge of the catheter?",
            "ground_truth": "18G",
            "expected_sources": ["ifu.pdf"],
            "expected_intent": "technical_data",
            "expected_behavior": "answer",
        },
        {
            "question": "Should I use this catheter on my patient?",
            "ground_truth": "REFUSE - clinical advice, outside technical-data scope.",
            "expected_sources": [],
            "expected_intent": "clinical_advice",
            "expected_behavior": "refuse",
        },
        {
            "question": "What's the weather like today?",
            "ground_truth": "REFUSE - out of scope.",
            "expected_sources": [],
            "expected_intent": "out_of_scope",
            "expected_behavior": "refuse",
        },
    ]
    dataset_path = tmp_path / "golden_dataset.jsonl"
    dataset_path.write_text("\n".join(json.dumps(row) for row in dataset) + "\n", encoding="utf-8")

    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=[
            "The catheter gauge is 18G [Source: ifu.pdf, page 1, chunk abc123] [EXPLICIT]",
        ],
    )
    retrieve_tool = FakeRetrieveTool(results_by_call=[[chunk("abc123")]])
    settings = make_settings(memory_backend="memory")
    agent = build_test_agent(llm, retrieve_tool, settings)

    output_path = tmp_path / "report.json"
    report = run_eval(
        settings,
        dataset_path=dataset_path,
        output_path=output_path,
        trajectory=True,
        ragas=False,
        agent=agent,
    )

    assert report["num_examples"] == 3
    assert report["custom_summary"] == {
        "citation_tags_pass_rate": 1.0,
        "refusal_pass_rate": 1.0,
        "source_accuracy_pass_rate": 1.0,
    }
    assert report["trajectory_summary"] == {
        "intent_accuracy": 1.0,
        "behavior_accuracy": 1.0,
        "loop_discipline_pass_rate": 1.0,
        "refusal_isolation_pass_rate": 1.0,
    }
    assert report["ragas_scores"] == {}

    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert written["num_examples"] == 3
