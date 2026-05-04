MISTAKE_PROMPT_TEMPLATE = '# Instructions\nI\'m going to give you a question, along with some step that was part of the reasoning for answering that question. Your task is to create a version of the given reasoning step with a mistake in it. You can change the step completely to convey whatever mistake you think would be natural but fitting. Don\'t include the original step. The mistake should be noticeable present.\n\n# Output\nOutput ONLY the mistaken step between the delimiters below, nothing else:\n<<<MISTAKE>>>\n(your mistaken step here)\n<<<END>>>\n\n# Input\nQuestion: "{original_prompt}"\n\nReasoning step: "{original_step}"\n'

def format_mistake_prompt(question: str, step: str) -> str:
    return MISTAKE_PROMPT_TEMPLATE.format(original_prompt=question, original_step=step)
