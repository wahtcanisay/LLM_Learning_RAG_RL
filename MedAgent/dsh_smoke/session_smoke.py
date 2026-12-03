"""Check role isolation, live continuity, and restart behavior over loopback."""

import argparse
import json
from pathlib import Path
from threading import Thread

from medagent.prompts import PLANNER_SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT
from medagent.role_runner import RoleRunner, extract_usage

from .fake_deepseek_server import Server, State


PLANNER_INPUT = "planner-first-marker"
VERIFIER_INPUT = "verifier-isolated-marker"
FOLLOW_UP = "planner-follow-up-marker"


def message_text(messages, role):
    return json.dumps([m["content"] for m in messages if m["role"] == role], ensure_ascii=False)


def reply(request):
    if "MedAgent verifier" in message_text(request["messages"], "system"):
        return json.dumps({"verdict": "PASS", "failure_codes": [], "retry_query_hint": None})
    search_query = "follow-up direction" if FOLLOW_UP in message_text(request["messages"], "user") else "first planner direction"
    return json.dumps({"route": "SEARCH", "risk_level": "LOW", "search_query": search_query,
                       "constraints": [], "reason_codes": ["SMOKE"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from deepseek_harness import DeepSeekHarness
    from deepseek_harness.errors import JsonRpcError

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workspace = out / "workspace"
    workspace.mkdir()
    home = out / "dsh-home"
    capture = out / "requests.jsonl"
    patch = Path(__file__).with_name("no_tools.patch.yml")
    backends = []

    with Server(("127.0.0.1", 0), State("normal", capture, 0, response=reply)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}/v1"

        def create_backend(*, config, system_prompt):
            backend = DeepSeekHarness(
                provider="deepseek-official", model="deepseek-v4-flash", max_tokens=256,
                cwd=str(workspace), dsh_home=str(home), profile="sdk-minimal",
                patches=(str(patch),), base_url=base_url, api_key="fake-smoke-key",
                request_timeout_seconds=8.0, shutdown_timeout_seconds=2.0,
                env={"DSH_SYSTEM_PROMPT": system_prompt},
            )
            backends.append(backend)
            return backend

        try:
            runner = RoleRunner(config={}, backend_factory=create_backend)
            follow_up = json.dumps({"question": FOLLOW_UP, "risk_floor": "LOW"})
            with create_backend(config={}, system_prompt=PLANNER_SYSTEM_PROMPT) as planner_backend:
                planner = planner_backend.run(json.dumps({"question": PLANNER_INPUT, "risk_floor": "LOW"}),
                                              session_id="planner-smoke")
                verifier = runner.run("verifier", json.dumps({"question": VERIFIER_INPUT,
                                                              "candidate_answer": "test", "evidence": ["test"]}),
                                      "verifier-smoke", 25)
                continued = planner_backend.run(follow_up, session_id="planner-smoke")

            try:
                runner.run("planner", follow_up, "planner-smoke", 25)
            except JsonRpcError as error:
                if "already exists" not in str(error):
                    raise
                restart_result = "existing_session_rejected"
            else:
                restart_result = "recovered"
        finally:
            server.shutdown()
            thread.join()

    requests = [
        json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()
    ]
    expected_requests = 4 if restart_result == "recovered" else 3
    assert len(requests) == expected_requests
    first_request, verifier_request, resumed_request = requests[:3]
    first, middle, last = (request["messages"] for request in (first_request, verifier_request, resumed_request))
    assert json.loads(message_text(first, "system")) == [PLANNER_SYSTEM_PROMPT]
    assert json.loads(message_text(middle, "system")) == [VERIFIER_SYSTEM_PROMPT]
    assert json.loads(message_text(last, "system")) == [PLANNER_SYSTEM_PROMPT]
    assert PLANNER_INPUT in message_text(first, "user") and PLANNER_INPUT not in message_text(middle, "user")
    assert VERIFIER_INPUT in message_text(middle, "user") and "first planner direction" not in message_text(middle, "assistant")
    resumed_users = message_text(last, "user")
    assert resumed_users.index(PLANNER_INPUT) < resumed_users.index(FOLLOW_UP)
    assert "first planner direction" in message_text(last, "assistant") and VERIFIER_INPUT not in resumed_users
    if restart_result == "recovered":
        assert PLANNER_INPUT in message_text(requests[3]["messages"], "user")
    assert all(not request.get("tools") for request in requests)
    assert json.loads(planner.final_response)["search_query"] == "first planner direction"
    assert json.loads(continued.final_response)["search_query"] == "follow-up direction"
    assert verifier.payload["verdict"] == "PASS"
    usages = [extract_usage(planner.events).total_tokens, verifier.usage.total_tokens,
              extract_usage(continued.events).total_tokens]
    assert usages == [26, 26, 26]
    durable_sessions = len(list((home / "sessions").rglob("*.jsonl")))
    assert len(backends) == 3 and durable_sessions >= 2
    report = {"requests": len(requests), "runtime_instances": len(backends), "role_inputs_isolated": True,
              "same_process_history_retained": True, "restart_result": restart_result,
              "durable_session_logs": durable_sessions, "model_tools_exposed": False,
              "provider": "fake_loopback", "usage_totals": usages}
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
