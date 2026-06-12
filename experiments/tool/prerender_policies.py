"""
Pre-render policy prompts for Tool Use experiments.

Parses ToolBench filtered data (conversations format) into ContextSegments,
then renders each tool policy and saves results as JSON files.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dcm.policies.base import A1_RecencyTruncate
from dcm.policies.tool import (
    T3_ToolSchemaPinned,
    T4_LastNToolOutputs,
    T5_ToolTraceCompression,
    T6_ToolStateLedger,
)
from dcm.segments import ContextSegments, ToolCall
from dcm.tokenizer import count_tokens


# ---------------------------------------------------------------------------
# ToolBench conversation parsing
# ---------------------------------------------------------------------------

def parse_toolbench_sample(item: dict) -> Optional[Dict[str, Any]]:
    """
    Parse a ToolBench conversation into structured fields.

    Returns dict with: system, user_query, tool_schemas, tool_calls, gold_answer
    or None if unparseable.
    """
    convs = item["conversations"]
    if len(convs) < 2:
        return None

    system_msg = convs[0]["value"] if convs[0]["from"] == "system" else ""
    user_query = convs[1]["value"] if convs[1]["from"] == "user" else ""

    # Extract tool schemas from system message
    tool_schemas = _extract_tool_schemas(system_msg)

    # Parse tool call traces from assistant + function turns
    tool_calls = []
    for i, turn in enumerate(convs[2:], start=2):
        if turn["from"] == "assistant":
            thought, action, action_input = _parse_assistant_turn(turn["value"])
            # Look ahead for function response
            result = None
            if i + 1 < len(convs) and convs[i + 1]["from"] == "function":
                result = convs[i + 1]["value"]

            if action and action != "Finish":
                tool_calls.append(ToolCall(
                    name=action,
                    arguments=action_input if isinstance(action_input, dict) else {"input": str(action_input)},
                    result=result,
                    error=None,
                ))

    # Extract gold answer from last assistant's Finish action
    last_asst = [c for c in convs if c["from"] == "assistant"][-1]["value"]
    match = re.search(r'"final_answer":\s*"(.*?)"', last_asst, re.DOTALL)
    if not match:
        return None
    gold_answer = match.group(1).strip()
    if len(gold_answer) <= 5:
        return None

    return {
        "system": system_msg,
        "user_query": user_query.strip(),
        "tool_schemas": tool_schemas,
        "tool_calls": tool_calls,
        "gold_answer": gold_answer,
    }


def _extract_tool_schemas(system_msg: str) -> List[Dict]:
    """Extract tool/API schemas from ToolBench system message."""
    # ToolBench stores schemas as Python dict literals in the system prompt
    match = re.search(
        r"you have access to the following APIs:\s*(\[.*?\])\s*$",
        system_msg,
        re.DOTALL | re.MULTILINE,
    )
    if not match:
        return []
    try:
        import ast
        schemas = ast.literal_eval(match.group(1))
        return schemas if isinstance(schemas, list) else []
    except Exception:
        return []


def _parse_assistant_turn(text: str) -> Tuple[str, str, Any]:
    """Parse Thought/Action/Action Input from an assistant turn."""
    thought = ""
    action = ""
    action_input = {}

    t_match = re.search(r"Thought:\s*(.*?)(?:Action|$)", text, re.DOTALL)
    if t_match:
        thought = t_match.group(1).strip()

    a_match = re.search(r"Action:\s*(.*?)(?:Action Input|$)", text, re.DOTALL)
    if a_match:
        action = a_match.group(1).strip()

    ai_match = re.search(r"Action Input:\s*(.*)", text, re.DOTALL)
    if ai_match:
        raw = ai_match.group(1).strip()
        try:
            action_input = json.loads(raw)
        except json.JSONDecodeError:
            action_input = {"raw": raw}

    return thought, action, action_input


def build_segments(parsed: Dict[str, Any]) -> ContextSegments:
    """Convert parsed ToolBench data into ContextSegments."""
    # Use a concise system prompt for the answer-generation task
    system = (
        "You are an expert assistant that answers questions using tool outputs. "
        "Based on the tool call history below, provide the final answer to the user's question.\n\n"
        "IMPORTANT: Provide a direct, concise answer. "
        "Provide your answer in <answer></answer> XML tags."
    )

    return ContextSegments(
        system=system,
        user_query=parsed["user_query"],
        tool_schemas=parsed["tool_schemas"],
        tool_traces=parsed["tool_calls"],
    )


# ---------------------------------------------------------------------------
# Policy rendering
# ---------------------------------------------------------------------------

POLICIES = {
    "T0_RawPrompt": None,  # special: renders everything without truncation
    "A1_RecencyTruncate": A1_RecencyTruncate,
    "T3_ToolSchemaPinned": T3_ToolSchemaPinned,
    "T4_LastNToolOutputs": T4_LastNToolOutputs,
    "T5_ToolTraceCompression": T5_ToolTraceCompression,
    "T6_ToolStateLedger": T6_ToolStateLedger,
}


def render_raw_prompt(segments: ContextSegments) -> str:
    """T0: Render full context without any truncation."""
    parts = []
    if segments.system:
        parts.append(segments.render_system())
    parts.append(segments.render_user_query())
    if segments.tool_schemas:
        parts.append(segments.render_tool_schemas())
    if segments.tool_traces:
        parts.append(segments.render_tool_traces())
    parts.append("\nAnswer:")
    return "".join(parts)


def make_policy(name: str):
    """Instantiate a policy by name."""
    cls = POLICIES[name]
    if cls is None:
        return None  # T0 handled separately
    return cls()


def render_sample(segments: ContextSegments, policy_name: str, policy, budget: int) -> str:
    if policy is None:
        return render_raw_prompt(segments)
    return policy.render(segments, budget)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pre-render tool policy prompts")
    parser.add_argument("--train-path", default="data/toolbench/train_filtered.json")
    parser.add_argument("--eval-path", default="data/toolbench/eval_filtered.json")
    parser.add_argument("--output-dir", default="data/toolbench/prerendered")
    parser.add_argument("--budget-max", type=int, default=4096)
    parser.add_argument("--train-samples", type=int, default=5000)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--policy", type=str, default=None, help="Render only this policy")
    parser.add_argument("--split", choices=["train", "eval", "both"], default="both")
    args = parser.parse_args()

    policy_names = [args.policy] if args.policy else list(POLICIES.keys())

    splits = {}
    if args.split in ("train", "both"):
        with open(args.train_path) as f:
            raw = json.load(f)
        if args.train_samples:
            raw = raw[: args.train_samples]
        splits["train"] = raw
    if args.split in ("eval", "both"):
        with open(args.eval_path) as f:
            raw = json.load(f)
        if args.eval_samples:
            raw = raw[: args.eval_samples]
        splits["eval"] = raw

    for split_name, raw_data in splits.items():
        out_dir = os.path.join(args.output_dir, split_name)
        os.makedirs(out_dir, exist_ok=True)

        # Parse all samples once
        print(f"\nParsing {split_name} ({len(raw_data)} raw samples)...")
        parsed_samples = []
        for i, item in enumerate(raw_data):
            parsed = parse_toolbench_sample(item)
            if parsed is not None:
                parsed["_idx"] = i
                parsed_samples.append(parsed)
        print(f"  {len(parsed_samples)} samples parsed successfully")

        for policy_name in policy_names:
            out_file = os.path.join(out_dir, f"{policy_name}.json")

            # Resume support
            if os.path.exists(out_file):
                with open(out_file) as f:
                    existing = json.load(f)
                done_ids = {s["_id"] for s in existing}
                remaining = [p for p in parsed_samples if str(p["_idx"]) not in done_ids]
                prerendered = existing
                if not remaining:
                    print(f"  {policy_name} ({split_name}): already complete")
                    continue
                print(f"  {policy_name} ({split_name}): resuming, {len(remaining)} remaining")
            else:
                remaining = parsed_samples
                prerendered = []

            policy = make_policy(policy_name)

            for parsed in tqdm(remaining, desc=f"  {policy_name}"):
                try:
                    segments = build_segments(parsed)
                    prompt = render_sample(segments, policy_name, policy, args.budget_max)
                    tokens = count_tokens(prompt)
                    prerendered.append({
                        "_id": str(parsed["_idx"]),
                        "question": parsed["user_query"],
                        "gold_answer": parsed["gold_answer"],
                        "prompt_body": prompt,
                        "tokens": tokens,
                    })
                except Exception as e:
                    prerendered.append({
                        "_id": str(parsed["_idx"]),
                        "question": parsed.get("user_query", ""),
                        "gold_answer": parsed.get("gold_answer", ""),
                        "error": str(e),
                    })

                if len(prerendered) % 100 == 0:
                    with open(out_file, "w") as f:
                        json.dump(prerendered, f)

            with open(out_file, "w") as f:
                json.dump(prerendered, f)

            valid = [s for s in prerendered if "tokens" in s]
            if valid:
                avg = sum(s["tokens"] for s in valid) / len(valid)
                print(f"    {len(valid)} samples, avg {avg:.0f} tokens")

    print("\nDone.")


if __name__ == "__main__":
    main()
