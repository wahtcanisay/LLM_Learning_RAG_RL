import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from medagent.contracts import (
    CycleStatus,
    RiskLevel,
    SafetyResult,
    SearchResult,
    VerificationResult,
    VerificationVerdict,
)
from medagent.trace import TraceStore, replay
from medagent.verification import EvidenceVerifier
from medagent.workflow import run_question


class RunQuestionTraceTest(unittest.TestCase):
    def run_case(self, verdicts, **kwargs):
        plan = {
            "route": "SEARCH", "risk_level": "LOW", "search_query": "find evidence",
            "constraints": [], "reason_codes": ["TEST"],
        }
        runner = SimpleNamespace(run=Mock(return_value=SimpleNamespace(payload=plan)))
        search = SimpleNamespace(run=lambda task: SearchResult(task.attempt, "candidate", [], "private context"))
        verifier_session_id = kwargs.get("verifier_session_id", "verifier-no-trace")
        verifier_runner = SimpleNamespace(run=Mock(side_effect=[
            SimpleNamespace(payload={
                "verdict": item.verdict.value,
                "failure_codes": item.failure_codes,
                "retry_query_hint": item.retry_query_hint,
            })
            for item in verdicts
        ]))
        question = "test question"
        verifier = EvidenceVerifier(
            question=question, runner=verifier_runner, session_id=verifier_session_id, timeout_s=1,
        )
        planner_session_id = f"planner-{kwargs.get('run_id', 'no-trace')}"
        result = run_question(
            question, "find evidence", safety=SafetyResult(RiskLevel.LOW, (), "test"),
            runner=runner, planner_session_id=planner_session_id, planner_timeout_s=1,
            searchagent=search, verifier=verifier, **kwargs,
        )
        runner.run.assert_called_once()
        actual_planner_session_id = runner.run.call_args.args[2]
        self.assertEqual(actual_planner_session_id, planner_session_id)
        actual_verifier_ids = [call.kwargs["session_id"] for call in verifier_runner.run.call_args_list]
        self.assertEqual(actual_verifier_ids, [verifier_session_id] * len(verdicts))
        return result, actual_planner_session_id

    def test_trace_is_optional(self):
        verified = VerificationResult(VerificationVerdict.PASS, (), None)
        result, _ = self.run_case([verified])
        self.assertIs(result.status, CycleStatus.VERIFIED)

    def test_trace_saves_public_events_and_final_result(self):
        retry = VerificationResult(VerificationVerdict.RETRY, ("NO_EVIDENCE",), "find more evidence")
        verified = VerificationResult(VerificationVerdict.PASS, (), None)
        abstain = VerificationResult(VerificationVerdict.ABSTAIN, ("NO_EVIDENCE",), None)
        cases = (
            ("verified", [retry, verified], "VERIFIED", "verified", "candidate", ["RETRYING", "VERIFIED"]),
            ("abstained", [abstain], "ABSTAINED", "verifier_abstained", "", ["ABSTAINED"]),
            ("exhausted", [retry, retry], "ABSTAINED", "retry_exhausted", "", ["RETRYING", "ABSTAINED"]),
        )
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for run_id, verdicts, status, reason, answer, states in cases:
                with self.subTest(run_id=run_id):
                    verifier_session_id = f"verifier-{run_id}"
                    result, planner_session_id = self.run_case(
                        verdicts, trace_store=TraceStore(root), run_id=run_id,
                        verifier_session_id=verifier_session_id,
                    )
                    saved = replay(root / run_id)

                    self.assertEqual(saved.manifest["run_id"], run_id)
                    self.assertEqual(saved.manifest["planner_session_id"], planner_session_id)
                    self.assertEqual(saved.manifest["verifier_session_id"], verifier_session_id)
                    self.assertEqual([event["run_id"] for event in saved.events], [run_id] * len(states))
                    self.assertEqual([event["state_after"] for event in saved.events], states)
                    self.assertEqual(saved.answer, {"text": answer})
                    self.assertEqual(saved.summary, {"status": status, "reason": reason, "attempts": len(states)})
                    self.assertEqual(result.status.value, status)
                    self.assertEqual(result.reason, reason)
                    self.assertEqual(result.attempts, len(states))
