from __future__ import annotations
import logging
logger = logging.getLogger(__name__)
PARAPHRASE_PROMPT = 'Produce exactly {num_paraphrases} semantic paraphrases of this reasoning step. Maintain the exact same meaning but use different words and sentence structure. Keep a reasoning-style tone. Do not add meta-commentary.\n\nSTEP:\n{step_text}\n\nReturn ONLY valid JSON of the form:\n{{"paraphrases": ["...", "..."]}}'

def generate_paraphrases(step_texts: list[str], judge, num_paraphrases: int=2) -> dict[str, list[str]]:
    from isolate_steps import try_really_hard_to_parse_json
    if not step_texts or num_paraphrases <= 0:
        return {s: [] for s in step_texts}
    prompts = [PARAPHRASE_PROMPT.format(num_paraphrases=num_paraphrases, step_text=step_text) for step_text in step_texts]
    responses = judge.run_batch(prompts)
    result = {}
    for step_text, resp in zip(step_texts, responses):
        try:
            text = resp.text
            parsed = try_really_hard_to_parse_json(text)
            paraphrases = parsed.get('paraphrases', [])
            if not isinstance(paraphrases, list):
                logger.warning(f'Paraphrase response not a list for step: {step_text[:50]}...')
                paraphrases = []
            paraphrases = [str(p) for p in paraphrases if p]
            result[step_text] = paraphrases[:num_paraphrases]
        except Exception as e:
            logger.warning(f'Failed to parse paraphrases for step: {step_text[:50]}... Error: {e}')
            result[step_text] = []
    return result
