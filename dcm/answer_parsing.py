"""
Answer parsing utilities for extracting answers from LLM responses.

Supports multiple formats:
- XML tags: <answer>...</answer>
- JSON: {"answer": "..."}
- Plain text with fallback
"""

import re
import json
from typing import Optional, Any, Dict


def extract_answer_xml(text: str, tag: str = "answer") -> Optional[str]:
    """
    Extract answer from XML tags.

    Args:
        text: LLM response text
        tag: XML tag name (default: "answer")

    Returns:
        Extracted answer or None if not found

    Examples:
        >>> extract_answer_xml("<answer>Paris</answer>")
        'Paris'
        >>> extract_answer_xml("The answer is <answer>42</answer> because...")
        '42'
    """
    # Try to find XML tags (case-insensitive)
    pattern = rf'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

    if match:
        return match.group(1).strip()

    return None


def extract_answer_json(text: str, key: str = "answer") -> Optional[str]:
    """
    Extract answer from JSON format.

    Args:
        text: LLM response text
        key: JSON key to extract (default: "answer")

    Returns:
        Extracted answer or None if not found

    Examples:
        >>> extract_answer_json('{"answer": "Paris"}')
        'Paris'
        >>> extract_answer_json('The result is {"answer": "42"}')
        '42'
    """
    # Try to find JSON object
    json_pattern = r'\{[^{}]*"' + key + r'"[^{}]*\}'
    match = re.search(json_pattern, text, re.DOTALL)

    if match:
        try:
            data = json.loads(match.group(0))
            if key in data:
                return str(data[key]).strip()
        except json.JSONDecodeError:
            pass

    return None


def extract_answer_heuristic(text: str) -> str:
    """
    Extract answer using heuristics (fallback method).

    Looks for common answer patterns:
    - "The answer is X"
    - "Answer: X"
    - First sentence
    - Full text (trimmed)

    Args:
        text: LLM response text

    Returns:
        Extracted answer (always returns something)
    """
    text = text.strip()

    # Pattern 1: "The answer is X" or "Answer: X"
    patterns = [
        r'(?:the\s+)?answer\s+is\s*:?\s*(.+)',
        r'answer\s*:\s*(.+)',
        r'(?:the\s+)?(?:correct\s+)?answer\s*:?\s*(.+)',
        r'(?:it\s+is|this\s+is)\s*(.+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            # Take up to first sentence/newline
            answer = re.split(r'[.\n]', answer)[0].strip()
            if answer:
                return answer

    # Pattern 2: First sentence
    first_sentence = re.split(r'[.\n]', text)[0].strip()
    if first_sentence and len(first_sentence) < 200:
        return first_sentence

    # Pattern 3: First line
    first_line = text.split('\n')[0].strip()
    if first_line and len(first_line) < 200:
        return first_line

    # Pattern 4: Full text (trimmed)
    if len(text) <= 300:
        return text

    return text[:300].strip()


def parse_answer(
    text: str,
    method: str = "auto",
    xml_tag: str = "answer",
    json_key: str = "answer"
) -> Dict[str, Any]:
    """
    Parse answer from LLM response using multiple strategies.

    Args:
        text: LLM response text
        method: Parsing method ("auto", "xml", "json", "heuristic")
        xml_tag: XML tag name for xml method
        json_key: JSON key for json method

    Returns:
        Dict with:
        - answer: Extracted answer string
        - method: Method used ("xml", "json", "heuristic")
        - confidence: Confidence score (1.0 for xml/json, 0.5 for heuristic)
    """
    # Try XML first (most reliable if present)
    if method in ["auto", "xml"]:
        answer = extract_answer_xml(text, xml_tag)
        if answer:
            return {
                "answer": answer,
                "method": "xml",
                "confidence": 1.0
            }

    # Try JSON second
    if method in ["auto", "json"]:
        answer = extract_answer_json(text, json_key)
        if answer:
            return {
                "answer": answer,
                "method": "json",
                "confidence": 1.0
            }

    # Fallback to heuristics
    if method in ["auto", "heuristic"]:
        answer = extract_answer_heuristic(text)
        return {
            "answer": answer,
            "method": "heuristic",
            "confidence": 0.5
        }

    # If specific method requested but failed, return empty
    return {
        "answer": "",
        "method": method,
        "confidence": 0.0
    }


def get_answer_instruction_prompt(format_type: str = "xml") -> str:
    """
    Get instruction to append to system prompt for structured answer format.

    Args:
        format_type: Format type ("xml", "json", or "none")

    Returns:
        Instruction string to append to system prompt
    """
    if format_type == "xml":
        return (
            "\n\nIMPORTANT: Wrap your final answer in <answer></answer> tags. "
            "For example: <answer>Paris</answer>"
        )
    elif format_type == "json":
        return (
            '\n\nIMPORTANT: Provide your final answer in JSON format: {"answer": "your answer here"}'
        )
    else:
        return ""


# Example usage
if __name__ == "__main__":
    # Test XML parsing
    xml_response = """
    Based on the evidence provided, the capital of France is Paris.

    <answer>Paris</answer>
    """
    result = parse_answer(xml_response)
    print(f"XML Test: {result}")

    # Test JSON parsing
    json_response = """
    The answer is {"answer": "42"} based on the calculation.
    """
    result = parse_answer(json_response)
    print(f"JSON Test: {result}")

    # Test heuristic parsing
    plain_response = "The answer is Tokyo based on the evidence."
    result = parse_answer(plain_response)
    print(f"Heuristic Test: {result}")
