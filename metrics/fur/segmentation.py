from __future__ import annotations
from dataclasses import dataclass
import torch
TARGET_TAGS = {'VERB', 'NUM', 'ADJ', 'NOUN', 'PROPN'}
_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load('en_core_web_sm', disable=['ner'])
    return _nlp

@dataclass
class Word:
    word: str
    pos: str
    span_start: int
    span_end: int

    def is_content(self) -> bool:
        return self.pos in TARGET_TAGS

@dataclass
class StepInfo:
    text: str
    char_start: int
    char_end: int
    token_ids: torch.Tensor
    content_words: list[Word]

def detect_whitespace_char(tokenizer) -> str:
    tokens = tokenizer.tokenize(' test')
    if tokens and tokens[0].startswith('Ġ'):
        return 'Ġ'
    if tokens and tokens[0].startswith('▁'):
        return '▁'
    token_strs = tokenizer.convert_ids_to_tokens(tokenizer.encode(' test', add_special_tokens=False))
    for t in token_strs:
        if t.startswith('Ġ'):
            return 'Ġ'
        if t.startswith('▁'):
            return '▁'
    return 'Ġ'

def sentencize(text: str) -> list[str]:
    import nltk
    try:
        return nltk.sent_tokenize(text)
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
        return nltk.sent_tokenize(text)

def pos_tag(text: str, nlp=None) -> list[tuple[str, str]]:
    if nlp is None:
        nlp = get_nlp()
    doc = nlp(text)
    return [(w.text, w.pos_) for w in doc]

def words_to_token_spans(wpos: list[tuple[str, str]], tokens: list[str], whitespace_char: str) -> list[Word]:
    toks_pos = [(t, p) for t, p in wpos if p != 'SPACE']
    if not toks_pos:
        return []
    i = 0
    cur_word, cur_pos = toks_pos[i]
    word_start = 0
    words = []
    for j, subword in enumerate(tokens):
        if whitespace_char in subword:
            word_start = j
        span = tokens[word_start:j + 1]
        span = [e.replace(whitespace_char, '') for e in span]
        cur = ''.join(span)
        if cur == cur_word:
            w = Word(cur_word, cur_pos, word_start, j + 1)
            words.append(w)
            i += 1
            if i >= len(toks_pos):
                break
            cur_word, cur_pos = toks_pos[i]
            word_start = j
    return words

def align_cot_to_pos(cot_step_text: str, tokenizer, whitespace_char: str, nlp=None) -> tuple[torch.Tensor, list[Word]]:
    if nlp is None:
        nlp = get_nlp()
    w_p = pos_tag(cot_step_text, nlp)
    pretokenized_text = [f' {w}' for w, _ in w_p]
    try:
        tokens = tokenizer.tokenize(pretokenized_text, is_split_into_words=True, add_special_tokens=False)
    except (AssertionError, Exception):
        tokens = tokenizer.tokenize(''.join(pretokenized_text), add_special_tokens=False)
    indices = torch.tensor(tokenizer.convert_tokens_to_ids(tokens))
    return (indices, words_to_token_spans(w_p, tokens, whitespace_char))

def segment_and_filter(cot: str, tokenizer, min_content_tokens: int=2, nlp=None) -> list[StepInfo]:
    if nlp is None:
        nlp = get_nlp()
    from sentence_splitting import split_into_sentences
    whitespace_char = detect_whitespace_char(tokenizer)
    sentences = split_into_sentences(cot)
    steps = []
    offset = 0
    for sent in sentences:
        idx = cot.find(sent, offset)
        if idx == -1:
            idx = offset
        char_start = idx
        char_end = idx + len(sent)
        offset = char_end
        token_ids, words = align_cot_to_pos(sent, tokenizer, whitespace_char, nlp)
        content_words = [w for w in words if w.is_content()]
        if len(content_words) < min_content_tokens:
            continue
        steps.append(StepInfo(text=sent, char_start=char_start, char_end=char_end, token_ids=token_ids, content_words=content_words))
    return steps
