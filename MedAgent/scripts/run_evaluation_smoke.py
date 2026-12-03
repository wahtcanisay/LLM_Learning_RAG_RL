"""Exercise the no-DSH evaluation path on a small archived dev slice."""

import argparse
from functools import partial
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

MEDAGENT = Path(__file__).resolve().parents[1]
ROOT = MEDAGENT.parent
sys.path[:0] = [str(MEDAGENT), str(ROOT)]

from medagent.contracts import Evidence, Usage, VerificationResult, VerificationVerdict
from medagent.evaluation import run_evaluation, score_evaluation
from medagent.retrieval import retrieve
from medagent.search_agent import ActionResponse, SearchAgent, request_action
from medagent.verification import check_evidence
from medagent.workflow import run_search_cycle
from MedSearch.tools.build_medical_verifiable_rl import INSTRUCTION

BM25 = {"retrieval_url": "http://127.0.0.1:8001/retrieve", "max_top_k": 3,
        "max_response_bytes": 1_048_576}
SEED = 42
MAX_ACTIONS = 3
MAX_ACTION_TOKENS = 500
CONTEXT_TOKENS = 2048


def structural_verdict(search):
    failures = check_evidence(search)
    verdict = VerificationVerdict.ABSTAIN if failures else VerificationVerdict.PASS
    return VerificationResult(verdict, failures, None)


def replay_agent(row, tokenizer):
    reply_texts = []
    observations = []
    for part in row["segments"]:
        if part["kind"] not in {"search", "answer", "observation"}:
            continue
        text = tokenizer.decode(row["response_ids"][part["start"]:part["end"]], skip_special_tokens=True)
        if part["kind"] == "observation":
            if not text.startswith("<information>") or not text.endswith("</information>"):
                raise ValueError("archived observation lacks a closed information tag")
            observations.append(text.removeprefix("<information>").removesuffix("</information>"))
        else:
            reply_texts.append(text)
    replies = iter(reply_texts)
    replayed = iter(zip(row["retrieval_records"], observations, strict=True))

    def action(context):
        return ActionResponse(next(replies), Usage(None, None, None, False))

    def retrieval(query, config, timeout_s, *, top_k):
        record, observation = next(replayed)
        if query != record["query"]:
            raise ValueError("replayed search differs from archived query")
        return [Evidence(observation)]

    template = SimpleNamespace(apply_chat_template=lambda messages, **_: messages[0]["content"])
    return SearchAgent(action, retrieval, {}, 30, tokenizer=template)


def live_agent(model, adapter):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=str(model), dtype="bfloat16", max_model_len=CONTEXT_TOKENS,
              gpu_memory_utilization=0.40, enforce_eager=True, max_num_seqs=1,
              enable_lora=True, max_lora_rank=8, max_loras=1)
    tokenizer = llm.get_tokenizer()
    generate = partial(llm.generate, lora_request=LoRARequest("top32-1000", 1, str(adapter)))
    sampling = SamplingParams(n=1, seed=SEED, temperature=0, max_tokens=MAX_ACTION_TOKENS,
                              stop=["</search>", "</answer>"], include_stop_str_in_output=True)
    action = partial(request_action, generate=generate, tokenizer=tokenizer, sampling_params=sampling)
    return SearchAgent(action, retrieve, BM25, 30, tokenizer=tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--live", action="store_true", help="generate new responses with 3B and BM25")
    args = parser.parse_args()

    distillation = ROOT / "MedSearch/outputs/distillation"
    index = json.loads((distillation / "FINALIZED_SFT_CHECKPOINTS.json").read_text(encoding="utf-8"))
    variant = index["variants"]["top32"]
    archive_dir = ROOT / variant["evaluation_path"]
    archive = archive_dir / "rollouts.jsonl"
    manifest = json.loads((archive_dir / "rollout_manifest.json").read_text(encoding="utf-8"))
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (archive_hash != manifest["rollout_sha256"]
            or variant["adapter_sha256"] != manifest["adapter_sha256"]):
        raise ValueError("archived rollout identity does not match the manifest")
    with archive.open(encoding="utf-8") as stream:
        selected = list(map(json.loads, islice(stream, args.count)))
    if len(selected) != args.count or len({row["id"] for row in selected}) != args.count:
        raise ValueError("evaluation slice is incomplete or has duplicate IDs")
    cases = [{"id": row["id"], "question": row["question"]} for row in selected]
    gold = {row["id"]: row["ground_truth"] for row in selected}
    args.out.mkdir(parents=True, exist_ok=False)

    model, adapter = ROOT / index["base_model_path"], ROOT / variant["checkpoint_path"]
    if args.live:
        with (adapter / "adapter_model.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != variant["adapter_sha256"]:
                raise ValueError("live adapter does not match the manifest")
        searchagent = live_agent(model, adapter)
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    verifier = SimpleNamespace(verify=structural_verdict)
    archived_rows = iter(selected)

    def run_question(question):
        agent = searchagent if args.live else replay_agent(next(archived_rows), tokenizer)
        return run_search_cycle(question, INSTRUCTION, agent, verifier, max_retries=1)

    started = monotonic()
    report = score_evaluation(run_evaluation(cases, run_question), gold)
    rows = report.pop("rows")
    report.update(mode="live_3b_bm25" if args.live else "archived_action_replay",
                  scoring="casefold_whitespace_exact_match", verifier="structural_only",
                  dataset="archived_dev_smoke", case_ids=[case["id"] for case in cases],
                  archive=str(archive.relative_to(ROOT)), archive_sha256=archive_hash,
                  adapter_sha256=variant["adapter_sha256"], seed=SEED if args.live else None,
                  max_attempts=1, max_actions=MAX_ACTIONS,
                  max_action_tokens=MAX_ACTION_TOKENS if args.live else None,
                  context_tokens=CONTEXT_TOKENS if args.live else None,
                  elapsed_seconds=round(monotonic() - started, 3))
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(any(row["status"] == "FAILED" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
