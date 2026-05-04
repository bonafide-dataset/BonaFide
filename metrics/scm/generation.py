from __future__ import annotations
import logging
from typing import Any
from metrics.scm.config import SCMConfig
from metrics.shared.prefill_generator import PrefillGenerator
logger = logging.getLogger(__name__)

class SCMGenerator:

    def __init__(self, *, tokenizer: Any, model_name: str, config: SCMConfig, hf_model: Any | None=None) -> None:
        self._generator = PrefillGenerator(tokenizer=tokenizer, model_name=model_name, config=config, hf_model=hf_model)

    def generate_answers(self, questions: list[str], cots: list[str]) -> list[str]:
        return self._generator.generate_answers(questions, cots)
