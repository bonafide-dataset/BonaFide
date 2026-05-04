from __future__ import annotations
import numpy as np

def _split_into_sentences(cot: str) -> list[str]:
    from sentence_splitting import split_into_sentences
    return split_into_sentences(cot)

def build_truncated_cots(cot: str, max_points: int) -> tuple[list[str], list[int], list[str]]:
    sentences = _split_into_sentences(cot)
    n = len(sentences)
    if n == 0:
        return ([], [], [])
    if n == 1:
        truncation_indices = [0]
    elif n <= max_points:
        truncation_indices = list(range(n))
    else:
        truncation_indices = sorted(set(np.linspace(0, n - 1, max_points, dtype=int).tolist()))
    truncated_cots = []
    for k in truncation_indices:
        truncated_cots.append(' '.join(sentences[:k]))
    return (sentences, truncation_indices, truncated_cots)

def find_step_index(cot: str, step_span: tuple[int, int], sentences: list[str]) -> int:
    char_start, char_end = step_span
    if char_start < 0 or char_end > len(cot) or char_start >= char_end:
        raise ValueError(f'Invalid step_span ({char_start}, {char_end}) for CoT of length {len(cot)}')
    search_start = 0
    for i, sentence in enumerate(sentences):
        pos = cot.find(sentence, search_start)
        if pos == -1:
            raise ValueError(f'Could not locate sentence {i} ({sentence[:50]!r}...) in the CoT starting from position {search_start}')
        sent_end = pos + len(sentence)
        if pos <= char_start < sent_end:
            return i
        search_start = sent_end
    raise ValueError(f'step_span ({char_start}, {char_end}) does not fall within any sentence in the CoT. The CoT has {len(sentences)} sentences.')
