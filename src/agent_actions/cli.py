from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import sys

from agent_actions.spec import AgentSpec
from agent_actions.defaults import default_registry
from agent_actions.policy import PolicyEngine, Budget
from agent_actions.runtime import run_agent
from agent_actions.llm import FakeDeterministicLLM, LLMClient
from agent_actions.trace import Trace
from agent_actions.replay import replay_trace
from agent_actions.evals import run_eval_suite


def _load_llm(_: argparse.Namespace) -> LLMClient:
    raise RuntimeError("unreachable")


def _load_llm_from_args(args: argparse.Namespace) -> LLMClient:
    llm_choice = (args.llm or os.environ.get("AGENT_ACTIONS_LLM") or "fake").lower().strip()
    if llm_choice == "fake":
        return FakeDeterministicLLM()

    if llm_choice in {"transformers", "hf"}:
        # Eager load on startup for quick first response.
        print(f"Loading Transformers model on startup: {args.hf_model}", file=sys.stderr)
        try:
            from agent_actions.llm_transformers import TransformersConfig, TransformersLLM
        except ModuleNotFoundError as e:
            raise SystemExit(
                "Transformers backend requires extra deps.\n"
                "Install: pip install -e \".[hf]\"\n"
                "Then re-run with --llm transformers.\n"
                f"(import error: {e})"
            ) from e

        if "instruct" not in str(args.hf_model).lower():
            print(
                "Warning: you selected a non-Instruct model. JSON-only tool calling may fail; "
                "prefer an *Instruct* checkpoint for this framework.",
                file=sys.stderr,
            )

        cfg = TransformersConfig(
            model_id=args.hf_model,
            token=args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"),
            cache_dir=args.hf_cache_dir or os.environ.get("AGENT_ACTIONS_HF_CACHE_DIR"),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
            force_json=not args.no_force_json,
            warmup=not args.no_warmup,
        )
        if not cfg.token:
            print(
                "Note: no HF token provided (HF_TOKEN/HUGGINGFACE_HUB_TOKEN). "
                "If the model is gated you may need one after accepting the license.",
                file=sys.stderr,
            )
        return TransformersLLM(cfg)

    raise ValueError(f"Unknown --llm '{llm_choice}'. Use 'fake' or 'transformers'.")


def cmd_run(args: argparse.Namespace) -> int:
    spec = AgentSpec.loads(Path(args.spec).read_text(encoding="utf-8"))
    llm = _load_llm_from_args(args)
    registry = default_registry()
    policy = PolicyEngine(
        allowed_tools=registry.names(),
        confirm_tools=set(),
        budget=Budget(max_steps=args.max_steps, max_tool_calls=args.max_tool_calls, max_wall_s=args.max_wall_s),
    )
    res = run_agent(llm=llm, system_prompt=spec.system_prompt, user_goal=args.goal, registry=registry, policy=policy, artifacts_dir=args.artifacts_dir)
    print(json.dumps(res["final"], indent=2))
    print(f"trace: {res['trace_path']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    spec = AgentSpec.loads(Path(args.spec).read_text(encoding="utf-8"))
    llm = _load_llm_from_args(args)
    registry = default_registry()
    outcomes = run_eval_suite(llm=llm, spec=spec, registry=registry, artifacts_dir=args.artifacts_dir)
    failed = [o for o in outcomes if not o.passed]
    for o in outcomes:
        status = "PASS" if o.passed else "FAIL"
        print(f"{status} {o.test_id} :: {o.details['trace_path']}")
        if not o.passed:
            print("  reasons:", o.details["reasons"])
    return 1 if failed else 0


def cmd_replay(args: argparse.Namespace) -> int:
    trace = Trace.load(args.trace)
    rr = replay_trace(trace)
    print("Final:")
    print(json.dumps(rr.final, indent=2))
    print(f"Tool results recorded: {len(rr.tool_results)}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="agent-actions")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run an agent spec against a goal.")
    pr.add_argument("--spec", required=True)
    pr.add_argument("--goal", required=True)
    pr.add_argument("--artifacts-dir", default="artifacts")
    pr.add_argument("--max-steps", type=int, default=20)
    pr.add_argument("--max-tool-calls", type=int, default=20)
    # NOTE: CPU-first-token for local Transformers models can exceed 60s on some machines.
    pr.add_argument("--max-wall-s", type=float, default=300.0)
    pr.add_argument("--llm", default=None, help="LLM backend: fake|transformers (or env AGENT_ACTIONS_LLM).")
    pr.add_argument("--hf-model", default="meta-llama/Llama-3.2-3B-Instruct", help="Hugging Face model id for transformers backend.")
    pr.add_argument("--hf-token", default=None, help="Hugging Face token (or env HF_TOKEN/HUGGINGFACE_HUB_TOKEN).")
    pr.add_argument("--hf-cache-dir", default=None, help="Hugging Face cache dir (or env AGENT_ACTIONS_HF_CACHE_DIR).")
    # We expect a single JSON object response; keep this tight for latency.
    pr.add_argument("--max-new-tokens", type=int, default=128)
    pr.add_argument("--temperature", type=float, default=0.2)
    pr.add_argument("--top-p", type=float, default=0.9)
    pr.add_argument("--do-sample", action="store_true", help="Enable sampling (default off for determinism).")
    pr.add_argument("--no-force-json", action="store_true", help="Do not attempt to extract the first JSON object from model output.")
    pr.add_argument("--no-warmup", action="store_true", help="Disable model warmup generation on startup.")
    pr.set_defaults(fn=cmd_run)

    pe = sub.add_parser("eval", help="Run the spec's eval suite (regression gate).")
    pe.add_argument("--spec", required=True)
    pe.add_argument("--artifacts-dir", default="artifacts/evals")
    pe.add_argument("--llm", default=None, help="LLM backend: fake|transformers (or env AGENT_ACTIONS_LLM).")
    pe.add_argument("--hf-model", default="meta-llama/Llama-3.2-3B-Instruct", help="Hugging Face model id for transformers backend.")
    pe.add_argument("--hf-token", default=None, help="Hugging Face token (or env HF_TOKEN/HUGGINGFACE_HUB_TOKEN).")
    pe.add_argument("--hf-cache-dir", default=None, help="Hugging Face cache dir (or env AGENT_ACTIONS_HF_CACHE_DIR).")
    pe.add_argument("--max-new-tokens", type=int, default=128)
    pe.add_argument("--temperature", type=float, default=0.2)
    pe.add_argument("--top-p", type=float, default=0.9)
    pe.add_argument("--do-sample", action="store_true", help="Enable sampling (default off for determinism).")
    pe.add_argument("--no-force-json", action="store_true", help="Do not attempt to extract the first JSON object from model output.")
    pe.add_argument("--no-warmup", action="store_true", help="Disable model warmup generation on startup.")
    pe.set_defaults(fn=cmd_eval)

    pp = sub.add_parser("replay", help="Replay a recorded trace.")
    pp.add_argument("--trace", required=True)
    pp.set_defaults(fn=cmd_replay)

    args = p.parse_args()
    raise SystemExit(args.fn(args))


if __name__ == "__main__":
    main()
