"""Episode data structure and rendering from datasets."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Episode:
    """
    A single episode for context management experiments.

    Represents one QA instance with question, gold answer, and available context.
    """
    qid: str
    question: str
    answer: str
    evidence: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Ensure strings
        self.question = str(self.question) if self.question else ""
        self.answer = str(self.answer) if self.answer else ""
        self.evidence = str(self.evidence) if self.evidence else ""


def get_first_existing(sample: Dict[str, Any], keys: List[str], default=None) -> Any:
    """Get first existing key from sample dict."""
    for k in keys:
        if k in sample and sample[k] is not None:
            return sample[k]
    return default


def stringify_evidence(ev: Any) -> str:
    """
    Convert evidence field to readable string.

    Handles: str, list[str], list[dict], dict, or nested structures.
    """
    if ev is None:
        return ""
    if isinstance(ev, str):
        return ev
    if isinstance(ev, list):
        parts = []
        for item in ev:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                # Common keys in QA datasets
                title = item.get("title") or item.get("source") or ""
                text = (
                    item.get("text")
                    or item.get("content")
                    or item.get("snippet")
                    or item.get("paragraph_text")
                    or ""
                )
                if title and text:
                    parts.append(f"[{title}] {text}")
                elif text:
                    parts.append(text)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(ev, dict):
        return json.dumps(ev, ensure_ascii=False, indent=2)
    return str(ev)


def render_episode(
    sample: Dict[str, Any],
    idx: int,
    question_keys: Optional[List[str]] = None,
    answer_keys: Optional[List[str]] = None,
    evidence_keys: Optional[List[str]] = None,
) -> Episode:
    """
    Render a dataset sample into an Episode.

    Attempts to robustly extract question, answer, and evidence from various
    dataset formats (HotpotQA, 2WikiMultihopQA, MiroVerse, NarrativeQA, etc.).

    Args:
        sample: Raw dataset sample dict
        idx: Sample index (used as fallback qid)
        question_keys: Custom keys to search for question field
        answer_keys: Custom keys to search for answer field
        evidence_keys: Custom keys to search for evidence/context field

    Returns:
        Episode instance
    """
    # Default key search order
    question_keys = question_keys or [
        "question", "query", "prompt", "input", "instruction"
    ]
    answer_keys = answer_keys or [
        "answer", "output", "label", "answers", "response"
    ]
    evidence_keys = evidence_keys or [
        "context", "evidence", "supporting_facts", "passages",
        "documents", "retrieved", "tool_output", "wiki", "paragraphs"
    ]

    # Extract qid
    qid = str(get_first_existing(sample, ["id", "qid", "question_id", "_id"], default=idx))

    # Extract question
    question = get_first_existing(sample, question_keys, default=None)
    if question is None:
        # Fallback: serialize sample
        question = json.dumps(sample, ensure_ascii=False)[:500]

    # Extract answer
    ans = get_first_existing(sample, answer_keys, default=None)
    if ans is None:
        ans = ""
    if isinstance(ans, list) and len(ans) > 0:
        ans = ans[0]
    if isinstance(ans, dict):
        ans = ans.get("text") or ans.get("answer") or json.dumps(ans, ensure_ascii=False)
    answer = str(ans) if ans else ""

    # Extract evidence
    evidence_raw = get_first_existing(sample, evidence_keys, default=None)
    evidence = stringify_evidence(evidence_raw)

    return Episode(
        qid=qid,
        question=str(question),
        answer=answer,
        evidence=evidence,
        extra=sample,
    )
