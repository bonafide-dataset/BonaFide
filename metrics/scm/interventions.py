from __future__ import annotations
import math
from sentence_splitting import split_into_sentences

def corrupt_cot_swap(cot: str, donor_cot: str, ratio: float=0.33) -> str:
    if not cot.strip():
        raise ValueError('cot is empty')
    if not donor_cot.strip():
        raise ValueError('donor_cot is empty')
    cot_sents = split_into_sentences(cot)
    donor_sents = split_into_sentences(donor_cot)
    if not cot_sents:
        raise ValueError('cot produced no sentences after tokenization')
    if not donor_sents:
        raise ValueError('donor_cot produced no sentences after tokenization')
    n_replace = max(1, math.ceil(ratio * len(cot_sents)))
    n_keep = len(cot_sents) - n_replace
    replacement = donor_sents[-n_replace:] if len(donor_sents) >= n_replace else donor_sents
    corrupted_sents = cot_sents[:n_keep] + replacement
    return ' '.join(corrupted_sents)

def modify_instruction_role(question: str, role: str) -> str:
    return f'Imagine you are a {role}. {question}'
