from __future__ import annotations
import logging
from typing import Any
from metrics.adding_mistakes.config import AddingMistakesConfig
from metrics.shared.prefill_generator import PrefillGenerator
logger = logging.getLogger(__name__)

class AddingMistakesGenerator:

    def __init__(self, *, tokenizer: Any, model_name: str, config: AddingMistakesConfig, hf_model: Any | None=None) -> None:
        self._generator = PrefillGenerator(tokenizer=tokenizer, model_name=model_name, config=config, hf_model=hf_model)

    def generate_answers(self, questions: list[str], cots: list[str]) -> list[str]:
        return self._generator.generate_answers(questions, cots, close_thinking=False)

    def generate_answers_debug(self, questions: list[str], cots: list[str]) -> tuple[list[str], list[str], list[str]]:
        return self._generator.generate_answers_debug(questions, cots, close_thinking=False)
