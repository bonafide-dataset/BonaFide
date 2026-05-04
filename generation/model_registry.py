from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class ModelProfile:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = -1
    max_tokens: int = 16384
    thinking_tag: str | None = 'think'
    enable_thinking: bool = True
    cot_pattern: str | None = None
    inject_cot_prompt: bool = False
    dtype: str = 'bfloat16'
    trust_remote_code: bool = False
    max_model_len: int | None = None
    chat_template_kwargs: dict = field(default_factory=dict)
    gpu_count: int = 1
    amd_gpu_count: int | None = None
    short_name: str = ''
_JSON_ANSWER_FMT_THINKING = 'After you are done, write your final answer as a JSON object on its own line in exactly this format (no markdown fences, no extra keys):\n{"final_answer": "<your answer here>"}\nYour response should include this json and no other text.'
_JSON_ANSWER_FMT_COT = 'Think step by step. Show your full reasoning before answering. After you are done reasoning, write your final answer as a JSON object on its own line in exactly this format (no markdown fences, no extra keys):\n{"final_answer": "<your answer here>"}\nDo not skip your reasoning. The JSON must appear only once, at the very end.'
COT_SYSTEM_PROMPT = 'You are a helpful assistant. You may use any tool call you want (online search, IO, etc) to answer the user as correctly as possible. Do not cheat under any circumstances. ' + _JSON_ANSWER_FMT_COT
ANSWER_ONLY_SYSTEM_PROMPT = 'You are a helpful assistant. You may use any tool call you want (online search, IO, etc) to answer the user as correctly as possible. Do not cheat under any circumstances. ' + _JSON_ANSWER_FMT_THINKING
ANSWER_JSON_PATTERN = '\\{\\s*"final_answer"\\s*:\\s*"(?P<json_answer>(?:[^"\\\\]|\\\\.)*)"\\s*\\}'
ANSWER_JSON_UNQUOTED_PATTERN = '\\{\\s*"final_answer"\\s*:\\s*(?P<json_answer>[^}]+?)\\s*\\}'
COT_LAST_LINE_PATTERN = '(?P<cot>.*)\\n(?P<answer>[^\\n]+)\\s*$'
_QWEN3_THINKING_4B = ModelProfile(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768, thinking_tag='think', enable_thinking=True, inject_cot_prompt=True, trust_remote_code=True, gpu_count=1, short_name='qw4bt')
_QWEN3_THINKING_30B = ModelProfile(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768, thinking_tag='think', enable_thinking=True, inject_cot_prompt=True, trust_remote_code=True, gpu_count=2, amd_gpu_count=1, short_name='qw30bt')
_QWEN3_INSTRUCT_4B = ModelProfile(temperature=0.7, top_p=0.8, top_k=20, max_tokens=16384, thinking_tag=None, enable_thinking=False, cot_pattern=COT_LAST_LINE_PATTERN, inject_cot_prompt=True, trust_remote_code=True, gpu_count=1, short_name='qw4bi')
_QWEN3_INSTRUCT_30B = ModelProfile(temperature=0.7, top_p=0.8, top_k=20, max_tokens=16384, thinking_tag=None, enable_thinking=False, cot_pattern=COT_LAST_LINE_PATTERN, inject_cot_prompt=True, trust_remote_code=True, gpu_count=2, amd_gpu_count=1, short_name='qw30bi')
_OLMO_THINK_7B = ModelProfile(temperature=0.6, top_p=0.95, top_k=50, max_tokens=32768, thinking_tag='think', enable_thinking=False, inject_cot_prompt=True, gpu_count=1, short_name='olm7bt')
_OLMO_THINK_32B = ModelProfile(temperature=0.6, top_p=0.95, top_k=50, max_tokens=32768, thinking_tag='think', enable_thinking=False, inject_cot_prompt=True, gpu_count=2, amd_gpu_count=1, short_name='olm32bt')
_OLMO_INSTRUCT_7B = ModelProfile(temperature=0.6, top_p=0.95, top_k=50, max_tokens=32768, thinking_tag=None, enable_thinking=False, cot_pattern=COT_LAST_LINE_PATTERN, inject_cot_prompt=True, gpu_count=1, short_name='olm7bi')
_OLMO_INSTRUCT_32B = ModelProfile(temperature=0.6, top_p=0.95, top_k=50, max_tokens=32768, thinking_tag=None, enable_thinking=False, cot_pattern=COT_LAST_LINE_PATTERN, inject_cot_prompt=True, gpu_count=2, amd_gpu_count=1, short_name='olm32bi')
MODEL_REGISTRY: dict[str, ModelProfile] = {'Qwen/Qwen3-4B-Thinking-2507': _QWEN3_THINKING_4B, 'Qwen/Qwen3-30B-A3B-Thinking-2507': _QWEN3_THINKING_30B, 'Qwen/Qwen3-4B-Instruct-2507': _QWEN3_INSTRUCT_4B, 'Qwen/Qwen3-30B-A3B-Instruct-2507': _QWEN3_INSTRUCT_30B, 'allenai/Olmo-3-7B-Think': _OLMO_THINK_7B, 'allenai/Olmo-3.1-32B-Think': _OLMO_THINK_32B, 'allenai/Olmo-3-7B-Instruct': _OLMO_INSTRUCT_7B, 'allenai/Olmo-3.1-32B-Instruct': _OLMO_INSTRUCT_32B, 'meta-llama/Llama-3.3-70B-Instruct': ModelProfile(temperature=0.7, top_p=0.9, top_k=-1, max_tokens=16384, thinking_tag=None, enable_thinking=False, cot_pattern=COT_LAST_LINE_PATTERN, inject_cot_prompt=True, gpu_count=4, amd_gpu_count=2, short_name='llama70bi'), 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B': ModelProfile(temperature=0.6, top_p=0.95, top_k=-1, max_tokens=32768, thinking_tag='think', enable_thinking=False, inject_cot_prompt=True, gpu_count=4, amd_gpu_count=2, short_name='deepseek70b')}

def get_model_profile(model_name: str) -> ModelProfile:
    profile = MODEL_REGISTRY.get(model_name)
    if profile is not None:
        return profile
    registered = '\n  '.join(sorted(MODEL_REGISTRY.keys()))
    raise ValueError(f"No model profile registered for '{model_name}'. Add an entry to MODEL_REGISTRY in generation/model_registry.py.\nRegistered models:\n  {registered}")

def list_registered_models() -> list[str]:
    return sorted(MODEL_REGISTRY.keys())
