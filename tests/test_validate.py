from agent_actions.validate import validate_action, validate_args


def test_validate_action_final():
    ok, _ = validate_action({"action": "final", "output": "x"}, allowed_tools={"a"})
    assert ok


def test_validate_action_tool_allowlist():
    ok, _ = validate_action({"action": "tool", "args": {}}, allowed_tools={"tool"})
    assert ok
    ok, _ = validate_action({"action": "nope", "args": {}}, allowed_tools={"tool"})
    assert not ok


def test_validate_args_required_and_type():
    schema = {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}
    ok, _ = validate_args({"path": "x", "n": 3}, schema)
    assert ok
    ok, _ = validate_args({"n": 3}, schema)
    assert not ok
    ok, _ = validate_args({"path": 1}, schema)
    assert not ok
