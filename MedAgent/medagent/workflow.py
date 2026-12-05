from typing import Protocol
from .trace import TraceStore
from .contracts import (
    SearchTask,
    SearchResult,
    SafetyResult,
    VerificationResult,
    SearchCycleResult,
    VerificationVerdict,
    CycleStatus,
    TraceEvent,
    Route,
)

from .prompts import build_search_prompt

from .planning import plan_request
from .role_runner import RoleRunner

# 预留接口设计
class SearchAgent(Protocol):
    def run(self, task:SearchTask) -> SearchResult:
        ...

class Verifier(Protocol):
    def verify(self, result:SearchResult) -> VerificationResult:
        ...

def run_search_cycle(
        question: str,
        instruction: str,
        searchagent: SearchAgent,
        verifier: Verifier,
        max_retries: int = 2,
        *,
        initial_search_hint: str = "",
        # TraceStore 为Harness运行记录器
        trace_store : TraceStore | None = None,
        run_id :str | None = None
) -> SearchCycleResult:
    """执行搜索、验证和按反馈重试，返回本轮循环的最终状态。"""

    # 限制重试次数，避免搜索循环无限进行。
    # region max_retries 校验
    if max_retries <= 0 or max_retries > 2:
        raise ValueError("max_retries must be 1 or 2")
    # endregion

    # 保存首次搜索所需的查询和验证反馈。
    current_hint = initial_search_hint
    feedback = None
    attempts = 0

    def record_verifier_transition(state_after: str) -> None:
        # 传入 trace_store 时，记录本轮审查结束后进入的状态。
        if trace_store is None:
            return 
        if run_id is None:
            raise ValueError("run_id is required when trace_store is provided")

        trace_store.append(
            TraceEvent(  # 追加到 events.jsonl 的一条记录
                # 本次运行和审查轮次
                run_id=run_id, 
                sequence=f"verifier-{attempts}", 
                # 记录谁完成审查、流程接下来去哪。
                actor="Verifier",
                state_before="VERIFYING",
                state_after=state_after,
                # 调用、用量、引用和错误信息暂留空。
                call_ids=None,
                usage=None,
                input_refs=(),
                output_refs=(),
                error=None,
            )
        )
        
    for attempt in range(max_retries):

        # 拼接新一轮query
        query = build_search_prompt(question, instruction, search_hint=current_hint)
        # 将当前查询和上轮失败反馈封装成一次搜索任务。
        seach_task = SearchTask(
                question=question,
                query=query,
                attempt=attempt,
                verifier_feedback=feedback,
            )
        # 执行搜索并记录实际尝试次数，再交给验证器判定。
        search_result = searchagent.run(task=seach_task)
        attempts += 1
        verification = verifier.verify(search_result)
        
        # 审查通过后结束循环。接线时在返回前记录 VERIFIED。
        if verification.verdict == VerificationVerdict.PASS:

            # 结果结构化保存为jsonl（）
            record_verifier_transition("VERIFIED")

            return SearchCycleResult(
                status=CycleStatus.VERIFIED,
                search=search_result,
                verification=verification,
                attempts=attempts,
                reason="verified",
            )
        
        elif verification.verdict == VerificationVerdict.ABSTAIN:

            record_verifier_transition("ABSTAINED")

            # 验证器无法确认时停止搜索，并保留当前结果。
            return SearchCycleResult(
                status=CycleStatus.ABSTAINED,
                search=search_result,
                verification=verification,
                attempts=attempts,
                reason="verifier_abstained",
            )

        elif verification.verdict == VerificationVerdict.RETRY:

            # 最后一轮仍要求重试时，直接以重试耗尽结束。
            if attempt == max_retries - 1:
                record_verifier_transition("ABSTAINED")

                return SearchCycleResult(
                    status=CycleStatus.ABSTAINED,
                    search=search_result,
                    verification=verification,
                    attempts=attempts,
                    reason="retry_exhausted",
                )
            
            # 重试必须提供新的非空查询，并把失败原因传给下一轮。
            retry_hint = verification.retry_query_hint

            # region retry_query_hint 校验
            if retry_hint is None or not retry_hint.strip():
                raise ValueError("RETRY requires a non-empty retry_query_hint")
            # endregion
            current_hint = retry_hint
            feedback = verification.failure_codes

            # 记录retry结构化保存为jsonl
            record_verifier_transition("RETRYING")
            
        else:
            # 未知判定不能被静默忽略。
            # region verification verdict 校验
            raise ValueError("unsupported verification verdict")
            # endregion
        

def run_question(
        question: str,
        instruction: str,
        *,
        safety: SafetyResult,
        runner: RoleRunner,
        planner_session_id: str,
        planner_timeout_s: float,
        searchagent: SearchAgent,
        verifier: Verifier,
        verifier_session_id: str | None = None,
        trace_store: TraceStore | None = None,
        run_id: str | None = None,
) -> SearchCycleResult:
    """调用 Planner，并执行 SEARCH 路线的搜索与验证。

    Args:
        question: 当前题目的原始问题。
        instruction: 传给 3B 模型的 Search-R1 搜索指令。
        safety: 校验计划时使用的安全检查结果，包含风险下限。
        runner: 执行 Planner 调用的 RoleRunner。
        planner_session_id: 本次 Planner 调用的会话 ID。
        planner_timeout_s: Planner 调用的超时秒数。
        searchagent: 执行检索并生成候选答案的搜索组件。
        verifier: 审查每轮候选答案和证据的验证组件。
        verifier_session_id: 与 verifier 使用的相同会话 ID，用于写入清单。
        trace_store: 可选的单题运行记录器。
        run_id: 启用记录时使用的运行 ID。

    Output:
        SearchCycleResult: 搜索循环的最终结果，包含状态、搜索结果、
        最后一次验证结果、尝试次数和结束原因。
    """

    # region Planner 规划与路由校验
    plan = plan_request(
        question=question,
        safety=safety,
        runner=runner,
        session_id=planner_session_id,
        timeout_s=planner_timeout_s,
    )

    if plan.route is not Route.SEARCH:
        raise NotImplementedError(f"Route {plan.route.value} is not wired yet")
    # endregion

    # region 初始化运行记录与会话清单
    if trace_store is not None:
        manifest: dict[str, object] = {
            "run_id": run_id,
            "planner_session_id": planner_session_id,
        }
        if verifier_session_id is not None:
            manifest["verifier_session_id"] = verifier_session_id
        trace_store.start(manifest)
    # endregion

    # region 执行检索、验证与补搜
    result = run_search_cycle(
        question=question,
        instruction=instruction,
        searchagent=searchagent,
        verifier=verifier,
        initial_search_hint=plan.search_query,
        trace_store=trace_store,
        run_id=run_id,
    )
    # endregion

    # region 保存最终答案与运行摘要
    if trace_store is not None:
        # 只有通过验证的候选答案才写入最终答案。
        answer_text = (
            result.search.candidate_answer
            if result.status is CycleStatus.VERIFIED
            else ""
        )
        trace_store.finish({
            "answer": {"text": answer_text},
            "summary": {
                "status": result.status.value,
                "reason": result.reason,
                "attempts": result.attempts,
            },
        })
    # endregion

    return result
