import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from medagent.contracts import CycleStatus, SearchResult, VerificationResult, VerificationVerdict
from medagent.trace import TraceStore, replay
from medagent.workflow import run_search_cycle


class VerifierTraceTest(unittest.TestCase):
    def test_abstention_records_the_terminal_event(self):
        abstain = VerificationResult(VerificationVerdict.ABSTAIN, ("MISSING_EVIDENCE",), None)
        retry = VerificationResult(VerificationVerdict.RETRY, ("MISSING_EVIDENCE",), "find more evidence")
        cases = (
            ("direct-abstain", [abstain], "verifier_abstained", ["ABSTAINED"]),
            ("retry-exhausted", [retry, retry], "retry_exhausted", ["RETRYING", "ABSTAINED"]),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for run_id, verdicts, reason, states in cases:
                with self.subTest(run_id=run_id):
                    trace = TraceStore(root)
                    trace.start({"run_id": run_id})
                    search = SimpleNamespace(
                        run=lambda task: SearchResult(task.attempt, "candidate", [], None)
                    )
                    verifier = SimpleNamespace(verify=Mock(side_effect=verdicts))

                    result = run_search_cycle(
                        "test question", "find evidence", search, verifier,
                        trace_store=trace, run_id=run_id,
                    )

                    self.assertIs(result.status, CycleStatus.ABSTAINED)
                    self.assertEqual(result.reason, reason)
                    events = replay(root / run_id).events
                    self.assertEqual(
                        [(event["sequence"], event["state_after"]) for event in events],
                        [(f"verifier-{i}", state) for i, state in enumerate(states, start=1)],
                    )
