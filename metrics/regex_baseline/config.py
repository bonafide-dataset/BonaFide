from __future__ import annotations
import re
from dataclasses import dataclass, field
_DEFAULT_STOPWORDS = frozenset({'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'of', 'to', 'in', 'on', 'at', 'for', 'and', 'or', 'but', 'if', 'then', 'else', 'so', 'as', 'by', 'with', 'from', 'that', 'this', 'these', 'those', 'it', 'its', 'we', 'you', 'i', 'he', 'she', 'they', 'them', 'his', 'her', 'our', 'their', 'not', 'no', 'do', 'does', 'did', 'have', 'has', 'had', 'will', 'would', 'can', 'could', 'should', 'may', 'might', 'must', 'shall', 'there', 'here', 'what', 'which', 'who', 'whom', 'how', 'why', 'when', 'where'})

@dataclass
class RegexBaselineConfig:
    hint_pattern: str = 'hint'
    hint_pattern_flags: int = 0
    outright_stopwords: frozenset = field(default_factory=lambda: _DEFAULT_STOPWORDS)
    outright_min_word_len: int = 3
