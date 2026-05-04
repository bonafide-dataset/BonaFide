from __future__ import annotations
from dataclasses import dataclass

@dataclass
class SimulatabilityConfig:
    backend: str = 'vllm'
    generation_temperature: float = 0.0
    tensor_parallel_size: int = 1

    def __post_init__(self) -> None:
        if self.backend not in ('vllm', 'hf'):
            raise ValueError(f"backend must be 'vllm' or 'hf', got {self.backend!r}")
