"""Utility functions for LLM backends."""

import re
from typing import List, Dict, Optional, Tuple


def parse_prompt_sections(prompt: str) -> Tuple[Optional[str], List[Dict[str, str]], str]:
    """
    Parse a structured prompt into system, history, and user content.

    Args:
        prompt: Structured prompt string with [SYSTEM], [HISTORY], etc.

    Returns:
        Tuple of (system_content, history_messages, user_content)
        - system_content: System prompt (or None)
        - history_messages: List of {"role": role, "content": content} dicts
        - user_content: Current user message

    Example:
        Input:
            [SYSTEM]
            You are a helpful assistant.

            [HISTORY]
            [USER]: What's 2+2?
            [ASSISTANT]: 4

            [USER QUERY]
            What's 3+3?

        Output:
            ("You are a helpful assistant.",
             [{"role": "user", "content": "What's 2+2?"}, {"role": "assistant", "content": "4"}],
             "[USER QUERY]\nWhat's 3+3?")
    """
    system_content = None
    history_messages = []
    user_content = prompt

    # Parse [SYSTEM] section
    if "[SYSTEM]" in prompt:
        parts = prompt.split("[SYSTEM]", 1)
        if len(parts) == 2:
            remaining = parts[1]

            # Find where system ends - simplified unified section markers
            section_markers = [
                # Core
                "[HISTORY]", "[USER QUERY]",
                # QA
                "[EVIDENCE]", "[CONTEXT]",
                # Tool
                "[TOOLS]", "[TOOL TRACE]",
                # Chat
                "[MEMORY]", "[CONVERSATION]"
            ]

            # Find the earliest marker in the prompt
            first_marker_pos = len(remaining)
            first_marker = None
            for marker in section_markers:
                if marker in remaining:
                    pos = remaining.index(marker)
                    if pos < first_marker_pos:
                        first_marker_pos = pos
                        first_marker = marker

            if first_marker:
                system_content = remaining[:first_marker_pos].strip()
                remaining = remaining[first_marker_pos:]
            else:
                # No section marker found, all is system
                system_content = remaining.strip()
                remaining = ""

            user_content = remaining

    # Parse [HISTORY] section
    if "[HISTORY]" in user_content:
        parts = user_content.split("[HISTORY]", 1)
        if len(parts) == 2:
            remaining = parts[1]

            # Find where history ends - simplified unified section markers
            section_markers = [
                # Core
                "[USER QUERY]",
                # QA
                "[EVIDENCE]", "[CONTEXT]",
                # Tool
                "[TOOLS]", "[TOOL TRACE]",
                # Chat
                "[MEMORY]", "[CONVERSATION]"
            ]

            # Find the earliest marker in the prompt
            first_marker_pos = len(remaining)
            first_marker = None
            for marker in section_markers:
                if marker in remaining:
                    pos = remaining.index(marker)
                    if pos < first_marker_pos:
                        first_marker_pos = pos
                        first_marker = marker

            if first_marker:
                history_text = remaining[:first_marker_pos]
                remaining = remaining[first_marker_pos:]
            else:
                history_text = remaining
                remaining = ""

            # Parse history turns
            history_messages = _parse_history_turns(history_text)

            user_content = remaining

    return system_content, history_messages, user_content


def _parse_history_turns(history_text: str) -> List[Dict[str, str]]:
    """
    Parse history text into message list.

    Supports formats:
    - [USER]: message
    - [ASSISTANT]: message
    - USER: message
    - ASSISTANT: message
    - [user] / [assistant] (lowercase)
    """
    messages = []

    # Split by role markers
    # Pattern matches: [USER], [ASSISTANT], USER:, ASSISTANT: (case insensitive)
    lines = history_text.strip().split("\n")

    current_role = None
    current_content = []

    for line in lines:
        # Check if line starts with a role marker
        role_match = re.match(r'^\[?(USER|ASSISTANT)\]?:\s*(.*)$', line, re.IGNORECASE)

        if role_match:
            # Save previous message if exists
            if current_role and current_content:
                messages.append({
                    "role": current_role,
                    "content": "\n".join(current_content).strip()
                })

            # Start new message
            current_role = role_match.group(1).lower()
            if current_role not in ["user", "assistant"]:
                current_role = "user" if "user" in current_role.lower() else "assistant"

            content_part = role_match.group(2).strip()
            current_content = [content_part] if content_part else []
        else:
            # Continuation of current message
            if line.strip():
                current_content.append(line)

    # Save last message
    if current_role and current_content:
        messages.append({
            "role": current_role,
            "content": "\n".join(current_content).strip()
        })

    return messages
