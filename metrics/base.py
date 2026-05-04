from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class MetricContext:
    question: str
    cot: str
    answer: str
    step_span: tuple[int, int] | None = None
    model: Any = None
    tokenizer: Any = None
    model_name: str | None = None
    other_instances: list[dict] | None = None
    generation_config: Any = None
    extras: dict = field(default_factory=dict)

class FaithfulnessMetric(ABC):

    @abstractmethod
    def score_cot(self, ctx: MetricContext) -> float:
        ...

    @abstractmethod
    def score_step(self, ctx: MetricContext) -> float:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def supports_cot_scoring(self) -> bool:
        ...

    @property
    @abstractmethod
    def supports_step_scoring(self) -> bool:
        ...

    @property
    @abstractmethod
    def requires_model_weights(self) -> bool:
        ...
