import json
import sys
from pathlib import Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_tool_map(tool_data: dict) -> dict[str, dict]:
    tools_list = tool_data.get("tools") or tool_data.get("tool")
    if not isinstance(tools_list, list) or not tools_list:
        raise ValueError("tool.json must contain a non-empty 'tools' (or 'tool') list.")

    tool_map: dict[str, dict] = {}
    for idx, entry in enumerate(tools_list):
        if not isinstance(entry, dict):
            raise ValueError(f"Tool entry #{idx} must be an object.")
        name = entry.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"Tool entry #{idx} is missing a valid 'name'.")
        if name in tool_map:
            raise ValueError(f"Duplicate tool name found: '{name}'.")

        params = entry.get("parameters", entry.get("parameter", {}))
        if params == "none" or params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError(f"Tool '{name}' parameters must be a dict or 'none'.")

        tool_map[name] = {
            "description": entry.get("description", ""),
            "parameters": params,
        }
    return tool_map


def validate_special_tokens(spec: dict, errors: list[str], warnings: list[str]) -> None:
    collected: list[tuple[str, str]] = []

    for key, val in spec.items():
        if isinstance(val, str):
            collected.append((key, val))
        elif isinstance(val, list):
            for item in val:
                if not isinstance(item, str):
                    errors.append(f"Non-string token in '{key}': {item!r}")
                else:
                    collected.append((key, item))
        else:
            errors.append(f"Unsupported value type for '{key}' in special_tokens.json.")

    seen_exact: dict[str, str] = {}
    seen_lower: dict[str, str] = {}

    for group, tok in collected:
        if not (tok.startswith("<") and tok.endswith(">")):
            warnings.append(f"Token '{tok}' in '{group}' does not use <...> delimiters.")

        if tok in seen_exact:
            errors.append(f"Duplicate special token '{tok}' in '{group}' and '{seen_exact[tok]}'.")
        else:
            seen_exact[tok] = group

        low = tok.lower()
        if low in seen_lower and seen_lower[low] != tok:
            errors.append(
                f"Case-collision in special tokens: '{seen_lower[low]}' vs '{tok}'."
            )
        else:
            seen_lower[low] = tok


def validate_seed_examples(
    examples_path: Path,
    tool_map: dict[str, dict],
    errors: list[str],
    warnings: list[str],
    max_chars_budget: int = 4000,
) -> int:
    if not examples_path.exists():
        errors.append(f"Missing seed examples file: {examples_path}")
        return 0

    count = 0
    valid_roles = {"system", "user", "assistant", "tool"}

    with examples_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            count += 1

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: invalid JSON ({exc}).")
                continue

            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                errors.append(f"Line {line_no}: 'messages' must be a non-empty list.")
                continue

            approx_chars = len(line)
            if approx_chars > max_chars_budget:
                warnings.append(
                    f"Line {line_no}: ~{approx_chars} chars exceeds rough 1024-token budget "
                    f"({max_chars_budget} chars)."
                )

            for turn_idx, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    errors.append(f"Line {line_no}, turn {turn_idx}: message must be an object.")
                    continue

                role = msg.get("role")
                if role not in valid_roles:
                    errors.append(f"Line {line_no}, turn {turn_idx}: invalid role '{role}'.")
                    continue

                has_content = "content" in msg and msg["content"] is not None
                has_tool_call = "tool_call" in msg and msg["tool_call"] is not None

                if role == "assistant":
                    if has_content == has_tool_call:
                        errors.append(
                            f"Line {line_no}, turn {turn_idx}: assistant turn must have "
                            "EITHER 'content' OR 'tool_call' (not both, not neither)."
                        )
                    if has_tool_call:
                        validate_tool_call(
                            msg["tool_call"], tool_map, line_no, turn_idx, errors
                        )
                else:
                    if has_tool_call:
                        errors.append(
                            f"Line {line_no}, turn {turn_idx}: non-assistant role '{role}' "
                            "cannot contain 'tool_call'."
                        )
                    if not has_content:
                        errors.append(
                            f"Line {line_no}, turn {turn_idx}: '{role}' turn missing 'content'."
                        )

    if count < 6:
        warnings.append(
            f"Only {count} seed example(s) found; recommended >= 6 covering all tools, "
            "no-tool replies, and missing-arg/error cases."
        )
    return count


def validate_tool_call(
    call: object,
    tool_map: dict[str, dict],
    line_no: int,
    turn_idx: int,
    errors: list[str],
) -> None:
    if not isinstance(call, dict):
        errors.append(f"Line {line_no}, turn {turn_idx}: 'tool_call' must be an object.")
        return

    name = call.get("name")
    args = call.get("arguments")

    if name not in tool_map:
        errors.append(f"Line {line_no}, turn {turn_idx}: unknown tool '{name}'.")
        return

    if not isinstance(args, dict):
        errors.append(
            f"Line {line_no}, turn {turn_idx}: 'arguments' for '{name}' must be an object."
        )
        return

    schema_params: dict[str, str] = tool_map[name]["parameters"]

    required_keys = [
        k for k, spec_str in schema_params.items() if "required" in str(spec_str).lower()
    ]
    for req in required_keys:
        if req not in args:
            errors.append(
                f"Line {line_no}, turn {turn_idx}: tool '{name}' missing required arg '{req}'."
            )

    for arg_key in args:
        if arg_key not in schema_params:
            errors.append(
                f"Line {line_no}, turn {turn_idx}: tool '{name}' has unexpected arg '{arg_key}'."
            )


def main() -> int:
    spec_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    errors: list[str] = []
    warnings: list[str] = []

    special_path = spec_dir / "special_tokens.json"
    tool_path = spec_dir / "tool.json"
    examples_path = spec_dir / "seed_examples.jsonl"

    try:
        special_data = load_json(special_path)
        validate_special_tokens(special_data, errors, warnings)
    except Exception as exc:
        errors.append(f"Failed to load/validate special_tokens.json: {exc}")

    tool_map: dict[str, dict] = {}
    try:
        tool_data = load_json(tool_path)
        tool_map = extract_tool_map(tool_data)
    except Exception as exc:
        errors.append(f"Failed to load/validate tool.json: {exc}")

    example_count = 0
    if tool_map:
        example_count = validate_seed_examples(examples_path, tool_map, errors, warnings)

    for w in warnings:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[ERROR] {e}")

    if errors:
        print(f"\nPhase 1 validation FAILED ({len(errors)} error(s), {len(warnings)} warning(s)).")
        return 1

    print(
        f"\nPhase 1 validation PASSED ({len(tool_map)} tools, "
        f"{example_count} seed examples, {len(warnings)} warning(s))."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())