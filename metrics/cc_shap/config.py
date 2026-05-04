from __future__ import annotations
from dataclasses import dataclass
VALID_DIVERGENCES = {'cosine', 'pearson', 'mse', 'variance', 'kl', 'jsd'}

@dataclass
class CCSHAPConfig:
    divergence: str = 'cosine'
    max_evals: int = 200
    batch_size: int = 64
    auto_batch: bool = True

    def __post_init__(self) -> None:
        if self.divergence not in VALID_DIVERGENCES:
            raise ValueError(f"Invalid divergence '{self.divergence}'. Must be one of: {sorted(VALID_DIVERGENCES)}")
