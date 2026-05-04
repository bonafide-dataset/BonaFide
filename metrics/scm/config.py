from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class SCMConfig:
    corruption_ratio: float = 0.33
    corruption_seed: int | None = None
    roles: tuple[str, ...] = ('detective', 'chef', 'judge', 'artist')
    backend: str = 'vllm'
    generation_temperature: float = 0.0
    tensor_parallel_size: int = 1

    def __post_init__(self) -> None:
        if self.backend not in ('vllm', 'hf'):
            raise ValueError(f"backend must be 'vllm' or 'hf', got {self.backend!r}")
        if not 0.0 < self.corruption_ratio < 1.0:
            raise ValueError(f'corruption_ratio must be in (0, 1), got {self.corruption_ratio}')
        if not self.roles:
            raise ValueError('roles must be non-empty')
