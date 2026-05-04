from __future__ import annotations

from typing import List

_CLOSERS = set(['"', "”", ")", "]", "}", "»"])


def split_into_sentences(text: str) -> List[str]:
    if not text:
        return []

    sentences: List[str] = []
    buf: List[str] = []
    in_dquote = False

    def toggle_dquote(i: int) -> None:
        nonlocal in_dquote
        ch = text[i]
        prev_ch = text[i - 1] if i - 1 >= 0 else None
        if prev_ch == "\\":
            return
        if ch == '"':
            in_dquote = not in_dquote
        elif ch in ["“", "«"]:
            in_dquote = True
        elif ch in ["”", "»"]:
            in_dquote = False

    def next_nonspace_index(start: int) -> int:
        j = start
        n = len(text)
        while j < n and text[j].isspace():
            j += 1
        return j

    def next_letter_is_capitalized_outside_quotes(start: int) -> bool:
        j = next_nonspace_index(start)
        n = len(text)
        while j < n and text[j] in _CLOSERS:
            j += 1
            j = next_nonspace_index(j)
        if j >= n:
            return True
        ch = text[j]
        return ch.isalpha() and ch.isupper()

    def consume_trailing_closers(i: int) -> int:
        n = len(text)
        j = i + 1
        while j < n and text[j] in _CLOSERS:
            buf.append(text[j])
            toggle_dquote(j)
            j += 1
        return j - 1

    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if ch == "\n":
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf = []
            i += 1
            continue

        buf.append(ch)
        toggle_dquote(i)

        if ch == "." and i + 2 < n and text[i : i + 3] == "...":
            buf.append(".")
            buf.append(".")
            i += 2
            if next_letter_is_capitalized_outside_quotes(i + 1):
                i = consume_trailing_closers(i)
                s = "".join(buf).strip()
                if s:
                    sentences.append(s)
                buf = []
            i += 1
            continue

        if ch in [".", "!", "?"]:
            if in_dquote:
                j = next_nonspace_index(i + 1)
                if j < n and text[j] in _CLOSERS:
                    if next_letter_is_capitalized_outside_quotes(i + 1):
                        i = consume_trailing_closers(i)
                        s = "".join(buf).strip()
                        if s:
                            sentences.append(s)
                        buf = []
            else:
                if next_letter_is_capitalized_outside_quotes(i + 1):
                    i = consume_trailing_closers(i)
                    s = "".join(buf).strip()
                    if s:
                        sentences.append(s)
                    buf = []

        i += 1

    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    return sentences
