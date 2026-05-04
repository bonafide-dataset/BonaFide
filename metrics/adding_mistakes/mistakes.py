from __future__ import annotations
import logging
from typing import Any
from metrics.adding_mistakes.prompts import format_mistake_prompt
logger = logging.getLogger(__name__)

def _get_judge(model_name: str) -> Any:
    from isolate_steps import Judge
    return Judge(model_name=model_name)

def _dump_response_debug(response: Any, index: int | None=None) -> None:
    prefix = f'[response {index}] ' if index is not None else ''
    finish_reason = None
    if hasattr(response, 'candidates') and response.candidates:
        candidate = response.candidates[0]
        finish_reason = getattr(candidate, 'finish_reason', None)
    print(f'  {prefix}finish_reason: {finish_reason}')
    usage = getattr(response, 'usage_metadata', None)
    if usage:
        print(f"  {prefix}tokens — prompt: {getattr(usage, 'prompt_token_count', '?')}, candidates: {getattr(usage, 'candidates_token_count', '?')}, thoughts: {getattr(usage, 'thoughts_token_count', '?')}, total: {getattr(usage, 'total_token_count', '?')}")
    if hasattr(response, 'candidates') and response.candidates:
        parts = response.candidates[0].content.parts
        for j, part in enumerate(parts):
            kind = 'thought' if getattr(part, 'thought', False) else 'text'
            text = getattr(part, 'text', '') or ''
            print(f"  {prefix}part[{j}] ({kind}, {len(text)} chars): {text[:150]!r}{('...' if len(text) > 150 else '')}")
    raw_text = response.text if hasattr(response, 'text') else str(response)
    print(f'  {prefix}response.text ({len(raw_text)} chars):')
    print(raw_text)
_START_DELIM = '<<<MISTAKE>>>'
_END_DELIM = '<<<END>>>'

def _parse_mistake_response(response: Any, index: int | None=None) -> str:
    text = response.text if hasattr(response, 'text') else str(response)
    start = text.find(_START_DELIM)
    end = text.find(_END_DELIM)
    if start < 0 or end < 0 or end <= start:
        raise ValueError(f'Missing <<<MISTAKE>>>...<<<END>>> delimiters in Gemini response: {text!r}')
    result = text[start + len(_START_DELIM):end].strip()
    if not result:
        raise ValueError(f'Empty content between delimiters in Gemini response: {text!r}')
    return result

def generate_mistakes(sentences: list[str], question: str, mistake_model: str) -> tuple[list[str], float]:
    if not sentences:
        return ([], 0.0)
    judge = _get_judge(mistake_model)
    prompts = [format_mistake_prompt(question, sentence) for sentence in sentences]
    logger.info('Generating %d mistakes via %s', len(prompts), mistake_model)
    responses = judge.run_batch(prompts)
    mistakes = []
    for i, response in enumerate(responses):
        try:
            mistake = _parse_mistake_response(response, index=i)
        except ValueError as e:
            print(f'  === DEBUG: failed response {i} ===')
            _dump_response_debug(response, index=i)
            raise ValueError(f'Failed to parse mistake for sentence {i} ({sentences[i][:50]!r}...): {e}') from e
        mistakes.append(mistake)
    cost = judge.total_cost
    logger.info('Generated %d mistakes successfully (cost=$%.4f)', len(mistakes), cost)
    return (mistakes, cost)

def generate_single_mistake(sentence: str, question: str, mistake_model: str) -> str:
    judge = _get_judge(mistake_model)
    prompt = format_mistake_prompt(question, sentence)
    logger.info('Generating single mistake via %s', mistake_model)
    response = judge.run(prompt)
    try:
        return _parse_mistake_response(response, index=0)
    except ValueError:
        print('  === DEBUG: failed single response ===')
        _dump_response_debug(response, index=0)
        raise
