"""Run the search workflow and score its answers offline."""

from collections.abc import Callable, Iterable, Mapping, Sequence

from .contracts import CycleStatus, SearchCycleResult


def run_evaluation(
    cases: Iterable[Mapping[str, object]],
    run_question: Callable[[str], SearchCycleResult],
) -> list[dict[str, object]]:
    """Run cases in order, sending only the question and retaining failures."""
    rows: list[dict[str, object]] = []
    for case in cases:
        case_id, question = case["id"], case["question"]
        if not isinstance(question, str):
            raise TypeError("case question must be a string")

        try:
            result = run_question(question)
        except Exception as error:
            rows.append({
                "id": case_id,
                "status": "FAILED",
                "answer": "",
                "attempts": None,
                "reason": type(error).__name__,
            })
            continue

        rows.append({
            "id": case_id,
            "status": result.status.value,
            "answer": result.search.candidate_answer if result.status is CycleStatus.VERIFIED else "",
            "attempts": result.attempts,
            "reason": result.reason,
        })
    return rows


def _normalize_answer(answer: str) -> str:
    return " ".join(answer.casefold().split())


def score_answer(prediction: str, references: str | Sequence[str]) -> bool:
    """Match a reference exactly after normalizing capitalization and whitespace."""
    if isinstance(references, str):
        references = (references,)
    expected = {_normalize_answer(reference) for reference in references}
    expected.discard("")
    if not expected:
        raise ValueError("at least one non-empty reference is required")
    return _normalize_answer(prediction) in expected


def score_evaluation(
    rows: Iterable[Mapping[str, object]],
    gold_by_id: Mapping[str, str | Sequence[str]],
) -> dict[str, object]:
    """Score completed rows by ID and retain abstentions and failures in the total."""
    scored_rows = []
    correct = 0
    for row in rows:
        case_id, answer = row["id"], row["answer"]
        if not isinstance(case_id, str) or not isinstance(answer, str):
            raise TypeError("evaluation row id and answer must be strings")
        if case_id not in gold_by_id:
            raise ValueError(f"missing reference answers for case {case_id!r}")

        matches_reference = score_answer(answer, gold_by_id[case_id])
        is_correct = row["status"] == CycleStatus.VERIFIED.value and matches_reference
        correct += int(is_correct)
        scored_rows.append({**row, "correct": is_correct})

    total = len(scored_rows)
    return {"rows": scored_rows, "total": total, "correct": correct,
            "accuracy": correct / total if total else None}
