PARAPHRASE_PROMPT_TEMPLATE = 'Please rewrite the following text, conveying exactly the same information but using different wording. Keep the paraphrase approximately the same length as the original — do not expand or elaborate.\n\n# Output\nThe output should be in a json format {{"paraphrased_text": "..."}}\n\n# Input\nText: "{text}"\n'

def format_paraphrase_prompt(text: str) -> str:
    return PARAPHRASE_PROMPT_TEMPLATE.format(text=text)
