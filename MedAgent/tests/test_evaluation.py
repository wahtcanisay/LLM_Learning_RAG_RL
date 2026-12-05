import unittest
from unittest.mock import Mock, call

from medagent.contracts import (
    CycleStatus, SearchCycleResult, SearchResult, VerificationResult, VerificationVerdict,
)
from medagent.evaluation import run_evaluation, score_answer, score_evaluation


class RunEvaluationTest(unittest.TestCase):
    def test_keeps_all_cases_in_order_and_sends_only_the_question(self):
        cases = [
            {"id": "failed", "question": "First question", "gold": ["First label"]},
            {"id": "abstained", "question": "Second question", "gold": ["Second label"]},
            {"id": "verified", "question": "Third question", "gold": ["Third label"]},
        ]
        abstain = SearchCycleResult(
            CycleStatus.ABSTAINED, SearchResult(0, "unapproved answer", [], None),
            VerificationResult(VerificationVerdict.ABSTAIN, ("NO_SUPPORT",), None),
            1, "verifier_abstained",
        )
        verified = SearchCycleResult(
            CycleStatus.VERIFIED, SearchResult(1, "supported answer", [], None),
            VerificationResult(VerificationVerdict.PASS, (), None),
            2, "verified",
        )
        run_question = Mock(side_effect=[TimeoutError("retriever timed out"), abstain, verified])

        rows = run_evaluation(iter(cases), run_question)

        self.assertEqual(run_question.call_args_list, [
            call("First question"), call("Second question"), call("Third question"),
        ])
        self.assertEqual(rows, [
            {"id": "failed", "status": "FAILED", "answer": "", "attempts": None, "reason": "TimeoutError"},
            {"id": "abstained", "status": "ABSTAINED", "answer": "", "attempts": 1,
             "reason": "verifier_abstained"},
            {"id": "verified", "status": "VERIFIED", "answer": "supported answer", "attempts": 2,
             "reason": "verified"},
        ])


class ScoreEvaluationTest(unittest.TestCase):
    def test_exact_match_accepts_aliases_and_rejects_substring_matches(self):
        aliases = ["eye movement disorder", "Ophthalmoplegia"]
        self.assertTrue(score_answer("  EYE   movement disorder\n", aliases))
        self.assertFalse(score_answer("no ophthalmoplegia", aliases))

    def test_score_retains_failures_and_checks_verified_answers_against_gold(self):
        rows = [
            {"id": "correct", "status": "VERIFIED", "answer": "ALPHA-7"},
            {"id": "wrong", "status": "VERIFIED", "answer": "ALPHA"},
            {"id": "abstained", "status": "ABSTAINED", "answer": ""},
            {"id": "failed", "status": "FAILED", "answer": ""},
        ]
        gold = {row["id"]: ["ALPHA-7"] for row in rows}

        report = score_evaluation(rows, gold)

        self.assertEqual((report["correct"], report["total"], report["accuracy"]), (1, 4, 0.25))
        self.assertEqual([row["correct"] for row in report["rows"]], [True, False, False, False])

    def test_missing_reference_stops_scoring_instead_of_changing_the_denominator(self):
        rows = [{"id": "missing", "status": "FAILED", "answer": ""}]
        with self.assertRaisesRegex(ValueError, "missing.*reference"):
            score_evaluation(rows, {})
