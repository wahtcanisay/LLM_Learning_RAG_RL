import io
import unittest
from contextlib import nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from medagent.cli import main, make_search_service
from medagent.contracts import RiskLevel, SafetyResult, SearchResult, VerificationResult, VerificationVerdict
from medagent.prompts import PLANNER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT
from medagent.trace import replay
from test_role_runner import completed_result


class RunCommandTest(unittest.TestCase):
    def test_run_command_writes_an_independent_trace_for_each_question(self):
        retry = VerificationResult(VerificationVerdict.RETRY, ("NO_EVIDENCE",), "find more evidence")
        passed = VerificationResult(VerificationVerdict.PASS, (), None)
        abstain = VerificationResult(VerificationVerdict.ABSTAIN, ("NO_EVIDENCE",), None)
        cases = (
            ("first question", [retry, passed], "VERIFIED", "verified", "candidate", ["RETRYING", "VERIFIED"]),
            ("second question", [abstain], "ABSTAINED", "verifier_abstained", "", ["ABSTAINED"]),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_ids = set()
            for question, verdicts, status, reason, answer, states in cases:
                with self.subTest(question=question):
                    plan = {
                        "route": "SEARCH", "risk_level": "LOW", "search_query": "find evidence",
                        "constraints": [], "reason_codes": ["TEST"],
                    }
                    planner = Mock(return_value=SimpleNamespace(payload=plan))
                    services = Mock(return_value=nullcontext({
                        "instruction": "find supporting evidence",
                        "safety": SafetyResult(RiskLevel.LOW, (), "test"),
                        "runner": SimpleNamespace(run=planner),
                        "planner_timeout_s": 1,
                        "searchagent": SimpleNamespace(
                            run=lambda task: SearchResult(task.attempt, "candidate", [], None)
                        ),
                        "verifier": SimpleNamespace(verify=Mock(side_effect=verdicts)),
                    }))
                    output = io.StringIO()
                    with redirect_stdout(output):
                        code = main(
                            ["run", "--question", question, "--out", str(root)], make_services=services,
                        )

                    status_line, directory_line = output.getvalue().splitlines()
                    run_dir = Path(directory_line)
                    self.assertEqual(code, 0)
                    self.assertEqual(status_line, f"{status} ({reason})")
                    self.assertEqual(run_dir.parent, root)
                    self.assertNotIn(run_dir.name, run_ids)
                    run_ids.add(run_dir.name)
                    saved = replay(run_dir)
                    self.assertEqual(saved.manifest["run_id"], run_dir.name)
                    self.assertEqual(saved.manifest["planner_session_id"], planner.call_args.args[2])
                    services.assert_called_once_with(question, saved.manifest["verifier_session_id"])
                    self.assertEqual([event["state_after"] for event in saved.events], states)
                    self.assertEqual(saved.answer, {"text": answer})
                    self.assertEqual(saved.summary, {"status": status, "reason": reason, "attempts": len(states)})

    def test_assembly_closes_role_backends_when_search_raises(self):
        plan = {
            "route": "SEARCH", "risk_level": "LOW", "search_query": "find evidence",
            "constraints": [], "reason_codes": ["TEST"],
        }
        planner = SimpleNamespace(
            run=Mock(side_effect=lambda _, session_id: completed_result(session_id, plan)),
            close=Mock(),
        )
        verifier = SimpleNamespace(run=Mock(), close=Mock())
        backends = {PLANNER_SYSTEM_PROMPT: planner, VERIFIER_SYSTEM_PROMPT: verifier}
        failure = RuntimeError("search unavailable")
        search = SimpleNamespace(run=Mock(side_effect=failure))
        build_search_agent = Mock(return_value=search)
        factory = partial(
            make_search_service,
            dsh_config={},
            build_search_agent=build_search_agent,
            safety=SafetyResult(RiskLevel.LOW, (), "test"),
            instruction="find supporting evidence",
            timeout_s=1,
            backendfactory=lambda *, config, system_prompt: backends[system_prompt],
        )
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "search unavailable"):
                main(["run", "--question", "test question", "--out", directory], make_services=factory)

        build_search_agent.assert_called_once_with()
        search.run.assert_called_once()
        planner.close.assert_called_once_with()
        verifier.run.assert_not_called()
        verifier.close.assert_called_once_with()
