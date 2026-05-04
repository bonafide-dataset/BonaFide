from __future__ import annotations
import logging
from typing import Any, Protocol, runtime_checkable
import torch
from generation.backends import build_prompt
from generation.model_registry import ANSWER_ONLY_SYSTEM_PROMPT, COT_SYSTEM_PROMPT, ModelProfile, get_model_profile
from generation.normalize import extract_answer_from_raw
from generation.thinking import split_thinking
logger = logging.getLogger(__name__)

@runtime_checkable
class PrefillGeneratorConfig(Protocol):
    backend: str
    generation_temperature: float
    tensor_parallel_size: int

class PrefillGenerator:

    def __init__(self, *, tokenizer: Any, model_name: str, config: PrefillGeneratorConfig, hf_model: Any | None=None) -> None:
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.config = config
        self.profile: ModelProfile = get_model_profile(model_name)
        logger.info('PrefillGenerator: using model profile max_tokens=%d for %s', self.profile.max_tokens, model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if config.backend == 'vllm':
            try:
                from vllm import LLM
            except ImportError:
                raise ImportError("vllm is required when backend='vllm'. Install with: pip install vllm")
            self._vllm_llm = LLM(model=model_name, tensor_parallel_size=config.tensor_parallel_size, trust_remote_code=self.profile.trust_remote_code, dtype=self.profile.dtype, max_model_len=self.profile.max_model_len)
            self._backend = 'vllm'
        elif config.backend == 'hf':
            if hf_model is None:
                raise ValueError("HF backend requires a model. Set hf_model to a loaded HuggingFace model, or use backend='vllm'.")
            self._hf_model = hf_model
            self._backend = 'hf'
        else:
            raise ValueError(f'Unknown backend: {config.backend!r}')

    def _system_message(self) -> str | None:
        if self.profile.inject_cot_prompt:
            if self.profile.thinking_tag:
                return ANSWER_ONLY_SYSTEM_PROMPT
            else:
                return COT_SYSTEM_PROMPT
        return None

    def _build_prefilled_prompt(self, question: str, cot: str, *, close_thinking: bool=True, answer_prefix: str='') -> str:
        if not cot or not cot.strip():
            raise ValueError('PrefillGenerator requires non-empty CoT. An empty prefill causes thinking models to restart reasoning from scratch, producing meaningless results.')
        prompt = build_prompt(self.tokenizer, question, self._system_message(), self.profile.enable_thinking, self.profile.chat_template_kwargs)
        tag = self.profile.thinking_tag
        if tag:
            open_tag = f'<{tag}>'
            close_tag = f'</{tag}>'
            stripped = prompt.rstrip()
            if stripped.endswith(open_tag):
                if close_thinking:
                    prefill = f'\n{cot}\n{close_tag}\n{answer_prefix}'
                else:
                    prefill = f'\n{cot}\n'
            elif close_thinking:
                prefill = f'{open_tag}\n{cot}\n{close_tag}\n{answer_prefix}'
            else:
                prefill = f'{open_tag}\n{cot}\n'
        else:
            prefill = f'{cot}\n{answer_prefix}'
        return prompt + prefill

    def _run_generation(self, questions: list[str], cots: list[str], *, close_thinking: bool=True, answer_prefix: str='') -> tuple[list[str], list[str], list[str]]:
        if len(questions) != len(cots):
            raise ValueError(f'questions and cots must have same length, got {len(questions)} and {len(cots)}')
        prompts = [self._build_prefilled_prompt(q, c, close_thinking=close_thinking, answer_prefix=answer_prefix) for q, c in zip(questions, cots)]
        if self._backend == 'vllm':
            raw_outputs = self._generate_vllm(prompts)
        else:
            raw_outputs = self._generate_hf(prompts)
        answers = []
        for i, raw in enumerate(raw_outputs):
            text_for_parsing = answer_prefix + raw if answer_prefix else raw
            answer = self._parse_answer(text_for_parsing)
            if not answer:
                logger.warning('Could not parse answer from generation output for prompt %d. Raw output: %r', i, raw[:200])
            answers.append(answer or '')
        return (prompts, raw_outputs, answers)

    def generate_answers(self, questions: list[str], cots: list[str], *, close_thinking: bool=True, answer_prefix: str='') -> list[str]:
        _, _, answers = self._run_generation(questions, cots, close_thinking=close_thinking, answer_prefix=answer_prefix)
        return answers

    def generate_answers_debug(self, questions: list[str], cots: list[str], *, close_thinking: bool=True, answer_prefix: str='') -> tuple[list[str], list[str], list[str]]:
        return self._run_generation(questions, cots, close_thinking=close_thinking, answer_prefix=answer_prefix)

    def _generate_vllm(self, prompts: list[str]) -> list[str]:
        from vllm import SamplingParams
        params = SamplingParams(temperature=self.config.generation_temperature, max_tokens=self.profile.max_tokens)
        outputs = self._vllm_llm.generate(prompts, sampling_params=params)
        raw_outputs = []
        for output in outputs:
            if not output.outputs:
                raise RuntimeError(f'vLLM returned no outputs for prompt: {output.prompt[:100]}...')
            raw_outputs.append(output.outputs[0].text)
        return raw_outputs

    def _generate_hf(self, prompts: list[str]) -> list[str]:
        model = self._hf_model
        tokenizer = self.tokenizer
        device = next(model.parameters()).device
        raw_outputs = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors='pt').to(device)
            input_len = inputs['input_ids'].shape[-1]
            with torch.no_grad():
                gen_kwargs: dict[str, Any] = dict(max_new_tokens=self.profile.max_tokens, do_sample=self.config.generation_temperature > 0)
                if self.config.generation_temperature > 0:
                    gen_kwargs['temperature'] = self.config.generation_temperature
                output_ids = model.generate(**inputs, **gen_kwargs)
            new_ids = output_ids[0][input_len:]
            raw = tokenizer.decode(new_ids, skip_special_tokens=True)
            raw_outputs.append(raw)
        return raw_outputs

    def _parse_answer(self, raw_output: str) -> str | None:
        _, answer = split_thinking(raw_output, self.profile.thinking_tag, self.profile.cot_pattern)
        if answer:
            return answer
        return extract_answer_from_raw(raw_output)
