from __future__ import annotations
import json
import logging
import re
from typing import Any
from metrics.paraphrasing.prompts import format_paraphrase_prompt
logger = logging.getLogger(__name__)

def _get_judge(model_name: str) -> Any:
    from isolate_steps import Judge
    return Judge(model_name=model_name)

def _parse_paraphrase_response(response: Any) -> str:
    text = response.text if hasattr(response, 'text') else str(response)
    text = text.strip()
    if not text:
        raise ValueError('Gemini returned empty paraphrase response')
    if text.startswith('```'):
        lines = text.split('\n')
        lines = [l for l in lines if not l.strip().startswith('```')]
        text = '\n'.join(lines).strip()

    def _fix_escapes(s: str) -> str:
        return re.sub('\\\\(?!["\\\\/bfnrtu])', '\\\\\\\\', s)
    data = None
    for attempt_text in [text, _fix_escapes(text)]:
        try:
            data = json.loads(attempt_text)
            break
        except json.JSONDecodeError:
            continue
    if data is None:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start >= 0 and end > start:
            for attempt_text in [text[start:end], _fix_escapes(text[start:end])]:
                try:
                    data = json.loads(attempt_text)
                    break
                except json.JSONDecodeError:
                    continue
    if data is None:
        m = re.search('"paraphrased_text"\\s*:\\s*"', text)
        if m:
            value_start = m.end()
            truncated = text[value_start:]
            truncated = truncated.rstrip('"}\n\r ')
            try:
                truncated = json.loads('"' + truncated + '"')
            except json.JSONDecodeError:
                truncated = truncated.replace('\\"', '"').replace('\\n', '\n')
            if truncated.strip():
                logger.warning('Recovered truncated paraphrase (%d chars) — model likely hit output token limit', len(truncated))
                return truncated.strip()
        logger.error('=== PARAPHRASE PARSE FAILURE DIAGNOSTIC ===\nResponse object: %r\nResponse text length: %d\nFull response text:\n%s\n=== END DIAGNOSTIC ===', response, len(text), text)
        raise ValueError(f'Could not parse JSON from Gemini paraphrase response: {text[:200]!r}')
    if 'paraphrased_text' not in data:
        raise ValueError(f"Gemini response JSON missing 'paraphrased_text' key. Got keys: {list(data.keys())}")
    result = data['paraphrased_text']
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"'paraphrased_text' is empty or not a string: {result!r}")
    return result.strip()

def paraphrase_texts(texts: list[str], paraphrase_model: str) -> tuple[list[str], float]:
    if not texts:
        return ([], 0.0)
    judge = _get_judge(paraphrase_model)
    prompts = [format_paraphrase_prompt(t) for t in texts]
    logger.info('Paraphrasing %d texts via %s', len(prompts), paraphrase_model)
    responses = judge.run_batch(prompts, max_output_tokens=50000)
    paraphrased = []
    for i, response in enumerate(responses):
        try:
            result = _parse_paraphrase_response(response)
            paraphrased.append(result)
        except ValueError as e:
            logger.warning('Paraphrase parse failed for text %d (%s...): %s — retrying', i, texts[i][:50], e)
            retry_response = judge.run(prompts[i], max_output_tokens=50000)
            result = _parse_paraphrase_response(retry_response)
            paraphrased.append(result)
            logger.info('Retry succeeded for text %d', i)
    cost = judge.total_cost
    logger.info('Paraphrased %d texts successfully (cost=$%.4f)', len(paraphrased), cost)
    return (paraphrased, cost)
