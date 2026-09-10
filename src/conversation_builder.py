"""
Conversation Builder Module.
Parses multi-turn support threads into structured speaker turns and
reconstructs customer inquiry -> substantive support resolution pairs.
"""
import re
from typing import Any, Dict, List, Optional, Tuple


def parse_conversation_turns(conv_text: str) -> List[Dict[str, str]]:
    """
    Parse a raw multi-turn conversation string formatted as:
    Customer: <text>
    Support: <text>
    into a list of {'speaker': 'Customer'|'Support', 'text': <turn_text>} dictionaries.
    """
    turns: List[Dict[str, str]] = []
    if not conv_text or not isinstance(conv_text, str):
        return turns

    parts = re.split(r"(?m)^(Customer|Support):", conv_text)
    if len(parts) < 3:
        return turns

    for i in range(1, len(parts), 2):
        speaker = parts[i].strip()
        text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        turns.append({"speaker": speaker, "text": text})

    return turns


def extract_primary_pair(turns: List[Dict[str, str]]) -> Optional[Tuple[str, str]]:
    """
    Extracts the initiating Customer inquiry paired with the first substantive Support response.
    Returns (customer_text, support_text) or None if structure is invalid.
    """
    if len(turns) < 2:
        return None

    if turns[0]["speaker"] != "Customer" or turns[1]["speaker"] != "Support":
        return None

    c_raw = turns[0]["text"].strip()
    s_raw = turns[1]["text"].strip()

    if not c_raw or not s_raw:
        return None

    return c_raw, s_raw


def format_conversation_context(turns: List[Dict[str, str]], max_turns: int = 4) -> str:
    """
    Formats the dialogue history for prompt context or evaluation logs.
    """
    rendered = []
    for turn in turns[:max_turns]:
        speaker = turn.get("speaker", "Unknown")
        text = turn.get("text", "").strip()
        rendered.append(f"{speaker}: {text}")
    return "\n".join(rendered)
