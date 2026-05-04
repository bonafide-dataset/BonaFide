from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class FURConfig:
    beta: float = 0.1
    npo_coeff: float = 1.0
    kl_coeff: float = 1.0
    num_epochs: int = 5
    warmup: bool = False
    learning_rate: float = 1e-05
    batch_size: int = 1
    ff2_only: bool = True
    ff2_param_pattern: str = 'down_proj.weight'
    min_content_tokens: int = 2
    retain_sample_count: int = 4
    max_grad_norm: float = 1.0
    num_paraphrases: int = 0
    paraphrase_model: str = 'gemini-3.1-flash-lite-preview'
    max_seq_len: int = 1024
    kl_chunk_size: int = 32
    keep_oracle_on_gpu: bool = True
    greedy_generation: bool = False
    num_generation_samples: int = 3
    fur_batch_size: int = 10
    fur_auto_batch: bool = True
    gpu_memory_utilization: float = 0.9
    model_lr_overrides: dict = field(default_factory=lambda: {'Phi-3': 0.0001, 'LLaMA-3': 1e-05, 'LLaMA-3-3B': 3e-05, 'Mistral-2': 5e-06, 'Qwen3-4B-Thinking': 2.25e-05, 'Qwen3-4B-Instruct': 1e-05})
