from pathlib import Path
from agent_actions.llm import FakeDeterministicLLM
from agent_actions.defaults import default_registry
from agent_actions.policy import PolicyEngine, Budget
from agent_actions.runtime import run_agent
from agent_actions.spec import AgentSpec


def test_runtime_writes_and_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sandbox").mkdir()

    spec_path = Path(__file__).parents[1] / "examples/specs/echo_agent.json"
    spec = AgentSpec.loads(spec_path.read_text(encoding="utf-8"))

    llm = FakeDeterministicLLM()
    reg = default_registry()
    policy = PolicyEngine(allowed_tools=reg.names(), confirm_tools=set(), budget=Budget(max_steps=10, max_tool_calls=10, max_wall_s=10.0))

    res = run_agent(llm=llm, system_prompt=spec.system_prompt, user_goal="Write and read", registry=reg, policy=policy, artifacts_dir="artifacts")
    assert res["final"]["action"] == "final"
    assert (tmp_path / "sandbox/hi.txt").exists()
