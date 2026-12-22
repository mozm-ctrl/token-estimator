"""Shared data structures."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import httpx

from .config import Settings


@dataclass
class Breakdown:
    text: int = 0
    image: int = 0
    video: int = 0
    audio: int = 0
    tools: int = 0
    overhead: int = 0

    @property
    def total(self) -> int:
        return self.text + self.image + self.video + self.audio + self.tools + self.overhead

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


@dataclass
class EstimateContext:
    """Per-request state shared by the provider estimators."""

    settings: Settings
    http: httpx.AsyncClient
    video_duration: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


@dataclass
class LocalEstimate:
    provider: str
    model: Optional[str]
    breakdown: Breakdown
    max_output_tokens: Optional[int]
