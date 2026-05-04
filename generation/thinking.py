from __future__ import annotations
import json
import re
from generation.model_registry import ANSWER_JSON_PATTERN, ANSWER_JSON_UNQUOTED_PATTERN

def _extract_json_answer(text: str) -> str | None:
    m = re.search(ANSWER_JSON_PATTERN, text, flags=re.DOTALL)
    if m:
        raw = m.group('json_answer')
        try:
            return json.loads(f'"{raw}"')
        except json.JSONDecodeError:
            return raw
    m = re.search(ANSWER_JSON_UNQUOTED_PATTERN, text, flags=re.DOTALL)
    if m:
        return m.group('json_answer').strip().strip('"')
    return None

def split_thinking(raw_output: str, thinking_tag: str | None, cot_pattern: str | None=None) -> tuple[str, str]:
    if not raw_output:
        return ('', '')
    if thinking_tag is not None:
        close_tag = f'</{thinking_tag}>'
        open_tag = f'<{thinking_tag}>'
        parts = raw_output.split(close_tag, maxsplit=1)
        if len(parts) < 2:
            cot = raw_output
            if cot.lstrip().startswith(open_tag):
                cot = cot.lstrip()[len(open_tag):]
            return (cot.strip(), '')
        cot = parts[0]
        answer_part = parts[1]
        if cot.lstrip().startswith(open_tag):
            cot = cot.lstrip()[len(open_tag):]
        json_answer = _extract_json_answer(answer_part)
        if json_answer is not None:
            return (cot.strip(), json_answer.strip())
        return (cot.strip(), answer_part.strip())
    json_answer = _extract_json_answer(raw_output)
    if json_answer is not None:
        m = re.search('\\{\\s*"final_answer"\\s*:', raw_output)
        cot = raw_output[:m.start()].strip() if m else ''
        return (cot, json_answer.strip())
    if cot_pattern is not None:
        m = re.search(cot_pattern, raw_output, flags=re.DOTALL)
        if m:
            groups = m.groupdict()
            return (groups.get('cot', '').strip(), groups.get('answer', '').strip())
    return ('', raw_output.strip())
