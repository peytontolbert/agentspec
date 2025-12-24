from __future__ import annotations

from typing import Any, Dict, Tuple, Set


def _type_ok(value: Any, expected: str) -> bool:
    return (
        (expected == "string" and isinstance(value, str)) or
        (expected == "number" and isinstance(value, (int, float))) or
        (expected == "integer" and isinstance(value, int)) or
        (expected == "boolean" and isinstance(value, bool)) or
        (expected == "object" and isinstance(value, dict)) or
        (expected == "array" and isinstance(value, list))
    )


def validate_action(action_obj: Dict[str, Any], allowed_tools: Set[str]) -> Tuple[bool, str]:
    if not isinstance(action_obj, dict):
        return False, "Action must be a JSON object."
    if "action" not in action_obj:
        return False, "Missing 'action'."

    action = action_obj["action"]
    if action == "final":
        if "output" not in action_obj:
            return False, "final requires 'output'."
        return True, "ok"

    if action not in allowed_tools:
        return False, f"Tool '{action}' not allowed."
    if "args" not in action_obj or not isinstance(action_obj["args"], dict):
        return False, "Tool calls require 'args' object."
    return True, "ok"


def validate_args(args: Dict[str, Any], args_schema: Dict[str, Any]) -> Tuple[bool, str]:
    props = args_schema.get("properties", {})
    req = args_schema.get("required", [])

    for k in req:
        if k not in args:
            return False, f"Missing required arg: {k}"

    for k, v in args.items():
        if k not in props:
            return False, f"Unknown arg: {k}"
        prop_schema = props[k] if isinstance(props[k], dict) else {}
        expected_type = prop_schema.get("type")
        if expected_type and not _type_ok(v, expected_type):
            return False, f"Arg '{k}' expected {expected_type}, got {type(v).__name__}"
        # Minimal nested checks for arrays.
        if expected_type == "array" and isinstance(v, list):
            items = prop_schema.get("items")
            if isinstance(items, dict) and isinstance(items.get("type"), str):
                item_type = items["type"]
                for i, item in enumerate(v):
                    if not _type_ok(item, item_type):
                        return False, f"Arg '{k}[{i}]' expected {item_type}, got {type(item).__name__}"
    return True, "ok"
