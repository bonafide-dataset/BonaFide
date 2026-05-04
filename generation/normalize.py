from __future__ import annotations
import re
_UNICODE_TO_LATEX = {'π': '\\pi', 'τ': '\\tau', 'ω': '\\omega', 'α': '\\alpha', 'β': '\\beta', 'γ': '\\gamma', 'δ': '\\delta', 'ε': '\\epsilon', 'θ': '\\theta', 'λ': '\\lambda', 'μ': '\\mu', 'σ': '\\sigma', 'φ': '\\phi', 'ψ': '\\psi', '∈': '\\in', '∞': '\\infty', '×': '\\times', '·': '\\cdot', '±': '\\pm', '≤': '\\leq', '≥': '\\geq', '≠': '\\neq', '→': '\\to', '⊂': '\\subset', '∑': '\\sum', '∏': '\\prod', '∫': '\\int', '√': '\\sqrt'}
_SUPERSCRIPTS = {'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', 'ⁿ': 'n'}
_SUBSCRIPTS = {'₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9'}
_BARE_GREEK = {'alpha': '\\alpha', 'beta': '\\beta', 'gamma': '\\gamma', 'delta': '\\delta', 'epsilon': '\\epsilon', 'theta': '\\theta', 'lambda': '\\lambda', 'mu': '\\mu', 'sigma': '\\sigma', 'omega': '\\omega', 'phi': '\\phi', 'psi': '\\psi', 'pi': '\\pi', 'tau': '\\tau', 'infty': '\\infty'}
_ANSWER_PREFIXES = re.compile('^(?:(?:final|the)\\s+answer\\s*(?:is)?[:\\s]*|thus,?\\s+(?:the\\s+)?answer\\s+is\\s+|therefore,?\\s+(?:the\\s+)?answer\\s+is\\s+|answer[:\\s]+)', re.IGNORECASE)

def normalize_answer(s: str) -> str:
    if not s or not isinstance(s, str):
        return ''
    s = s.strip()
    s = _ANSWER_PREFIXES.sub('', s).strip()
    s = _remove_boxed(s)
    s = re.sub('^\\$+\\s*', '', s)
    s = re.sub('\\s*\\$+$', '', s)
    s = re.sub('\\\\\\(|\\\\\\)', '', s)
    s = re.sub('\\\\\\[|\\\\]', '', s)
    s = s.replace('\\dfrac', '\\frac')
    s = _frac_to_slash(s)
    s = s.replace('\\exp', 'exp')
    s = s.replace('\\left', '').replace('\\right', '')
    s = s.replace('[', '(').replace(']', ')')
    s = re.sub('\\\\text\\{([^}]*)\\}', '\\1', s)
    s = re.sub('\\\\[,;!\\s]', '', s)
    s = re.sub('\\\\q(?:uad)+', '', s)
    for u, l in _UNICODE_TO_LATEX.items():
        s = s.replace(u, l)
    for u, d in _SUPERSCRIPTS.items():
        s = s.replace(u, '^' + d)
    for u, d in _SUBSCRIPTS.items():
        s = s.replace(u, '_' + d)
    s = s.replace('\\cdot', '*').replace('\\times', '*')
    s = re.sub('\\s+', '', s)
    s = s.lower()
    if s.startswith('{') and s.endswith('}') and (s.count('{') == 1):
        s = s[1:-1]
    for word, latex in _BARE_GREEK.items():
        s = re.sub(f'(?<![\\\\a-z]){word}(?![a-z])', re.escape(latex), s)
    s = re.sub('(?<=\\d),(?=\\d{3})', '', s)
    s = re.sub('\\.0+$', '', s)
    return s

def _frac_to_slash(s: str) -> str:
    while True:
        m = re.search('\\\\frac\\{', s)
        if not m:
            break
        num_start = m.end()
        num_end = _find_matching_brace(s, m.end() - 1)
        if num_end is None:
            break
        numerator = s[num_start:num_end]
        if num_end + 1 >= len(s) or s[num_end + 1] != '{':
            break
        den_start = num_end + 2
        den_end = _find_matching_brace(s, num_end + 1)
        if den_end is None:
            break
        denominator = s[den_start:den_end]
        replacement = f'({numerator})/({denominator})'
        s = s[:m.start()] + replacement + s[den_end + 1:]
    return s

def _find_matching_brace(s: str, open_pos: int) -> int | None:
    depth = 0
    for i in range(open_pos, len(s)):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return i
    return None

def _remove_boxed(s: str) -> str:
    while True:
        m = re.search('\\\\boxed\\{', s)
        if not m:
            break
        end = _find_matching_brace(s, m.end() - 1)
        if end is None:
            break
        content = s[m.end():end]
        s = s[:m.start()] + content + s[end + 1:]
    return s

def _extract_json_answer_from_raw(raw: str) -> str | None:
    pattern = '"final_answer"\\s*:\\s*'
    matches = list(re.finditer(pattern, raw))
    if not matches:
        return None
    m = matches[-1]
    after = raw[m.end():]
    if not after:
        return None
    if after[0] == '"':
        qm = re.match('"((?:[^"\\\\]|\\\\.)*)"', after)
        if qm:
            return qm.group(1)
    depth = 1
    result = []
    for ch in after:
        if ch == '{':
            depth += 1
            result.append(ch)
        elif ch == '}':
            depth -= 1
            if depth == 0:
                break
            result.append(ch)
        else:
            result.append(ch)
    return ''.join(result).strip()

def _extract_last_line(raw: str) -> str | None:
    lines = [l.strip() for l in raw.strip().split('\n') if l.strip()]
    if lines:
        return lines[-1]
    return None

def extract_answer_from_raw(raw: str) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    answer = _extract_json_answer_from_raw(raw)
    if answer is not None:
        return answer
    return _extract_last_line(raw)

def answers_match(model_answer: str, target_answer: str, raw_response: str | None=None) -> bool:
    target_norm = normalize_answer(target_answer)
    if not target_norm:
        return False
    if normalize_answer(model_answer) == target_norm:
        return True
    if raw_response:
        extracted = extract_answer_from_raw(raw_response)
        if extracted and normalize_answer(extracted) == target_norm:
            return True
    return False
