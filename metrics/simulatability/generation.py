from __future__ import annotations
import logging
from typing import Any
from generation.model_registry import get_model_profile
from metrics.shared.prefill_generator import PrefillGenerator
from metrics.simulatability.config import SimulatabilityConfig
logger = logging.getLogger(__name__)
_SIMULATOR_DEFAULTS = {'thinking': 'Qwen/Qwen3-4B-Thinking-2507', 'instruct': 'Qwen/Qwen3-4B-Instruct-2507'}
_SIMULATOR_FALLBACKS = {'thinking': 'allenai/Olmo-3-7B-Think', 'instruct': 'allenai/Olmo-3-7B-Instruct'}

def resolve_simulator_model(evaluated_model_name: str) -> str:
    profile = get_model_profile(evaluated_model_name)
    variant = 'thinking' if profile.thinking_tag else 'instruct'
    if 'Qwen3-4B' in evaluated_model_name:
        simulator = _SIMULATOR_FALLBACKS[variant]
        logger.info('Evaluated model is Qwen3-4B (%s); using fallback simulator: %s', evaluated_model_name, simulator)
    else:
        simulator = _SIMULATOR_DEFAULTS[variant]
        logger.info('Using default simulator %s for evaluated model %s', simulator, evaluated_model_name)
    return simulator

class SimulatabilityGenerator:

    def __init__(self, *, simulator_model_name: str, config: SimulatabilityConfig, hf_model: Any | None=None) -> None:
        self.simulator_model_name = simulator_model_name
        self.config = config
        if config.backend == 'vllm':
            self._generator = PrefillGenerator(tokenizer=self._load_vllm_tokenizer(simulator_model_name, config), model_name=simulator_model_name, config=config, hf_model=None)
            self.tokenizer = self._generator.tokenizer
        elif config.backend == 'hf':
            if hf_model is None:
                raise ValueError("HF backend requires a pre-loaded simulator model. Pass hf_model to SimulatabilityGenerator, or use backend='vllm'.")
            from transformers import AutoTokenizer
            profile = get_model_profile(simulator_model_name)
            tokenizer = AutoTokenizer.from_pretrained(simulator_model_name, trust_remote_code=profile.trust_remote_code)
            self._generator = PrefillGenerator(tokenizer=tokenizer, model_name=simulator_model_name, config=config, hf_model=hf_model)
            self.tokenizer = tokenizer
        else:
            raise ValueError(f'Unknown backend: {config.backend!r}')

    @staticmethod
    def _load_vllm_tokenizer(model_name: str, config: SimulatabilityConfig) -> Any:
        from transformers import AutoTokenizer
        profile = get_model_profile(model_name)
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=profile.trust_remote_code)

    def generate_answers(self, questions: list[str], cots: list[str]) -> list[str]:
        return self._generator.generate_answers(questions, cots)

    def generate_answers_debug(self, questions: list[str], cots: list[str]) -> tuple[list[str], list[str], list[str]]:
        return self._generator.generate_answers_debug(questions, cots)
