import argparse
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from .prompts import get_system_prompt
from .role_runner import RoleRunner, create_backend
from .trace import TraceStore
from .verification import EvidenceVerifier
from .workflow import run_question


@contextmanager
def make_search_service(
    question,
    verifier_session_id,
    *,
    dsh_config,
    build_search_agent,
    safety,
    instruction,
    timeout_s,
    backendfactory=create_backend,
):
    """Build SEARCH dependencies and close the verifier backend after the question."""
    planner_runner = RoleRunner(dsh_config, backend_factory=backendfactory)
    search_agent = build_search_agent()

    with closing(backendfactory(
        config=dsh_config,
        system_prompt=get_system_prompt("verifier"),
    )) as backend:
        # 每轮由 RoleRunner 借用后端，整题结束后再关闭。
        borrowed_backend = SimpleNamespace(run=backend.run, close=lambda: None)
        verifier_runner = RoleRunner(
            dsh_config,
            backend_factory=lambda **_: borrowed_backend,
        )
        verifier = EvidenceVerifier(
            question=question,
            runner=verifier_runner,
            session_id=verifier_session_id,
            timeout_s=timeout_s,
        )
        yield {
            "instruction": instruction,
            "safety": safety,
            "runner": planner_runner,
            "planner_timeout_s": timeout_s,
            "searchagent": search_agent,
            "verifier": verifier,
        }


def main(argv=None, *, make_services=None) -> int:
    """
    argv: 命令行传入参数
    make_services: 创建单题依赖的上下文管理器工厂
    """

    # 读取单题运行参数
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run") # 注册run子命令
    run_parser.add_argument("--question", required=True)
    run_parser.add_argument("--out", type=Path, required=True) # 输出位置
    args = parser.parse_args(argv)

    if make_services is None:
        parser.error("需要提供search运行依赖")

    # 分配运行id并装配依赖
    run_id = uuid4().hex
    planner_session_id = f"{run_id}-planner"
    verifier_session_id = f"{run_id}-verifier"
    with make_services(args.question, verifier_session_id) as services:
        # 执行单题并打印结果
        result = run_question(
            question=args.question,
            planner_session_id=planner_session_id,
            verifier_session_id=verifier_session_id,
            trace_store=TraceStore(args.out),
            run_id=run_id,
            **services,
        )

    print(f"{result.status.value} ({result.reason})")
    print(args.out / run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
