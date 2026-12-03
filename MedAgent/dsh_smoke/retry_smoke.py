"""Run Planner, scripted search and a two-turn Verifier over local DSH."""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

from medagent.contracts import (
    CycleStatus, Evidence, RiskLevel, Route, SafetyResult, SearchResult, VerificationVerdict,
)
from medagent.planning import plan_request
from medagent.prompts import PLANNER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT
from medagent.role_runner import RoleRunner, create_backend
from medagent.trace import TraceStore, replay
from medagent.verification import EvidenceVerifier
from medagent.workflow import run_search_cycle

from .fake_deepseek_server import Server, State
from .session_smoke import message_text


QUESTION = "What fact is supported by the test passages?"
INSTRUCTION = "Search for supporting evidence."
PLAN = {
    "route": "SEARCH", "risk_level": "LOW", "search_query": "look for first passage",
    "constraints": [], "reason_codes": ["SMOKE"],
}
RETRY = {"verdict": "RETRY", "failure_codes": ["MISSING_EVIDENCE"], "retry_query_hint": "look for retry passage"}
PASS = {"verdict": "PASS", "failure_codes": [], "retry_query_hint": None}


def payload(turn):
    return {
        "question": QUESTION,
        "candidate_answer": f"answer-{turn}",
        "evidence": [f"passage-{turn}"],
    }


def structured_messages(messages, role):
    return [json.loads(content) for content in json.loads(message_text(messages, role))]


def reply(request):
    messages = request["messages"]
    if json.loads(message_text(messages, "system")) == [PLANNER_SYSTEM_PROMPT]:
        return json.dumps(PLAN)
    latest = structured_messages(messages, "user")[-1]
    return json.dumps(RETRY if latest == payload(0) else PASS)


def run_cycle(config, session_id, initial_search_hint, trace_store, run_id):
    def search(task):
        is_retry = task.attempt == 1
        expected_hint = RETRY["retry_query_hint"] if is_retry else PLAN["search_query"]
        expected_feedback = tuple(RETRY["failure_codes"]) if is_retry else None
        assert task.query == f"{INSTRUCTION}\nQuestion: {QUESTION}\nSearch hint: {expected_hint}"
        assert task.verifier_feedback == expected_feedback
        current = payload(task.attempt)
        return SearchResult(task.attempt, current["candidate_answer"], [Evidence(current["evidence"][0])], None)

    with closing(create_backend(config=config, system_prompt=VERIFIER_SYSTEM_PROMPT)) as backend:
        # The smoke cycle owns DSH. Each RoleRunner turn only borrows it.
        borrowed_backend = SimpleNamespace(run=backend.run, close=lambda: None)
        runner = RoleRunner(config, backend_factory=lambda **_: borrowed_backend)
        verifier = EvidenceVerifier(question=QUESTION, runner=runner, session_id=session_id, timeout_s=25)
        return run_search_cycle(
            QUESTION, INSTRUCTION, SimpleNamespace(run=search), verifier, initial_search_hint=initial_search_hint,
            trace_store=trace_store, run_id=run_id,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    workspace = out / "workspace"
    out.mkdir(parents=True)
    workspace.mkdir()
    capture = out / "requests.jsonl"
    run_id = uuid4().hex
    trace_store = TraceStore(out / "traces")
    trace_store.start({"run_id": run_id, "provider": "fake_loopback"})
    planner_session_id = f"{run_id}-planner"
    verifier_session_id = f"{run_id}-verifier"
    home = out / "dsh-home"

    with Server(("127.0.0.1", 0), State("normal", capture, 0, response=reply)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = {
                "model": "deepseek-v4-flash",
                "workspace": workspace,
                "dsh_home": home,
                "patch_path": Path(__file__).with_name("no_tools.patch.yml"),
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "api_key": "fake-smoke-key",
            }
            planner = RoleRunner(config, backend_factory=create_backend)
            safety = SafetyResult(RiskLevel.LOW, (), "smoke")
            plan = plan_request(QUESTION, safety, planner, planner_session_id, 25)
            assert plan.route is Route.SEARCH
            result = run_cycle(config, verifier_session_id, plan.search_query, trace_store, run_id)
        finally:
            server.shutdown()
            thread.join()

    assert (result.status, result.attempts) == (CycleStatus.VERIFIED, 2)
    assert result.verification.verdict is VerificationVerdict.PASS
    assert result.search.candidate_answer == payload(1)["candidate_answer"]
    run_dir = out / "traces" / run_id
    events = replay(run_dir).events
    assert [(e["run_id"], e["sequence"], e["actor"], e["state_before"], e["state_after"])
            for e in events] == [
        (run_id, "verifier-1", "Verifier", "VERIFYING", "RETRYING"),
        (run_id, "verifier-2", "Verifier", "VERIFYING", "VERIFIED"),
    ]
    requests = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    planning, first, second = [request["messages"] for request in requests]
    assert json.loads(message_text(planning, "system")) == [PLANNER_SYSTEM_PROMPT]
    assert structured_messages(planning, "user") == [{"question": QUESTION, "risk_floor": "LOW"}]
    assert all(json.loads(message_text(messages, "system")) == [VERIFIER_SYSTEM_PROMPT]
               for messages in (first, second))
    assert structured_messages(first, "user") == [payload(0)]
    assert structured_messages(first, "assistant") == []
    assert structured_messages(second, "user") == [payload(0), payload(1)]
    assert structured_messages(second, "assistant") == [RETRY]
    assert all(not request.get("tools") for request in requests)
    sessions_dir = home / "sessions"
    if os.name == "nt":
        # DSH nests logs under an encoded workspace path that can exceed MAX_PATH.
        prefix = "\\\\?\\UNC\\" if sessions_dir.drive.startswith("\\\\") else "\\\\?\\"
        sessions_dir = Path(prefix + str(sessions_dir).removeprefix("\\\\"))
    sessions = list(sessions_dir.rglob("*.jsonl"))
    assert len(sessions) == 2

    report = {
        "planner_session_id": planner_session_id,
        "verifier_session_id": verifier_session_id,
        "planner_route": plan.route.value,
        "planner_hint_reached_search": True,
        "role_messages_isolated": True,
        "attempts": result.attempts,
        "requests": len(requests),
        "durable_session_logs": len(sessions),
        "verdicts": ["RETRY", result.verification.verdict.value],
        "verifier_trace_states": [e["state_after"] for e in events],
        "trace_path": (run_dir / "events.jsonl").relative_to(out).as_posix(),
        "retry_hint_reached_search": True,
        "second_request_includes_prior_verdict": True,
        "second_user_message_has_new_answer_and_evidence": True,
        "model_tools_exposed": False,
        "provider": "fake_loopback",
    }
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
